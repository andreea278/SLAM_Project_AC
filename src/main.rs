use macroquad::prelude::*;
use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap, VecDeque};

// ============================================================
// CONFIG UI
// ============================================================

const ROWS: i32 = 60;
const PANEL_W: f32 = 700.0;
const MARGIN: f32 = 20.0;

const WIDTH: f32 = PANEL_W * 2.0 + MARGIN * 3.0;
const HEIGHT: f32 = PANEL_W + MARGIN * 2.0;

const CELL: f32 = PANEL_W / ROWS as f32;

fn rgb(r: u8, g: u8, b: u8) -> Color {
    Color::from_rgba(r, g, b, 255)
}
const WHITE: Color = Color::from_rgba(255, 255, 255, 255);
const BLACK: Color = Color::from_rgba(0, 0, 0, 255);
const GREY: Color = Color::from_rgba(140, 140, 140, 255);
const DARK: Color = Color::from_rgba(30, 30, 30, 255);
const BLUE: Color = Color::from_rgba(60, 110, 255, 255);
const GREEN: Color = Color::from_rgba(0, 180, 70, 255);
const YELLOW: Color = Color::from_rgba(240, 220, 90, 255);
const ORANGE: Color = Color::from_rgba(255, 165, 0, 255);
const TURQUOISE: Color = Color::from_rgba(64, 224, 208, 255);

// ============================================================
// CONFIG SLAM
// ============================================================

// LiDAR
const NUM_RAYS: usize = 180;
const MAX_RANGE: f32 = 16.0;
const RAY_STEP: f32 = 0.10;
const RANGE_NOISE: f32 = 0.015;

// Mișcare / control
const DT: f32 = 0.10;
const V_MAX: f32 = 2.0;
const W_MAX: f32 = 2.6;

// Zgomot odometrie (predicția SLAM)
const ODO_TRANS_STD: f32 = 0.015;
const ODO_ROT_STD: f32 = (0.6_f32).to_radians();

// Log-odds
const L_OCC: f32 = 0.85;
const L_FREE_HIT: f32 = -0.20;
const L_FREE_NOHIT: f32 = -0.08;
const L_MIN: f32 = -5.0;
const L_MAX: f32 = 5.0;

// Praguri
const OCC_THR: f32 = 0.70;
const FREE_THR: f32 = -0.50;
const OCC_PROTECT: f32 = 2.0;

// Scan matching
const BOOTSTRAP_FRAMES: i32 = 25;
const MIN_HITS_FOR_MATCH: usize = 18;
const MIN_MATCH_GAIN: f32 = 0.010;
const W_TRANS_PRIOR: f32 = 0.35;
const W_ROT_PRIOR: f32 = 0.08;

// Planificare
const UNKNOWN_COST: f32 = 8.0;
const REPLAN_EVERY: i32 = 12;

// Inflation plan
const SOFT_OCC_THR: f32 = 0.35;
const INFLATE_RAD: i32 = 1;

// ============================================================
// Helpers
// ============================================================

fn clampf(x: f32, a: f32, b: f32) -> f32 {
    if x < a { a } else if x > b { b } else { x }
}
fn clampi(x: i32, a: i32, b: i32) -> i32 {
    if x < a { a } else if x > b { b } else { x }
}
fn norm_angle(th: f32) -> f32 {
    let two_pi = 2.0 * std::f32::consts::PI;
    ((th + std::f32::consts::PI).rem_euclid(two_pi)) - std::f32::consts::PI
}

fn to_cell(x: f32, y: f32) -> (i32, i32) {
    (y.floor() as i32, x.floor() as i32)
}
fn in_bounds(r: i32, c: i32) -> bool {
    r >= 0 && c >= 0 && r < ROWS && c < ROWS
}
fn cell_center(r: i32, c: i32) -> (f32, f32) {
    (c as f32 + 0.5, r as f32 + 0.5)
}

fn gaussian(std: f32) -> f32 {
    let u1 = clampf(macroquad::rand::gen_range(0.0, 1.0), 1e-6, 1.0);
    let u2 = macroquad::rand::gen_range(0.0, 1.0);
    let z0 = (-2.0 * u1.ln()).sqrt() * (2.0 * std::f32::consts::PI * u2).cos();
    z0 * std
}

// ============================================================
// World + SLAM state
// ============================================================

#[derive(Clone)]
struct World {
    occ: Vec<bool>,
}
impl World {
    fn new() -> Self {
        Self { occ: vec![false; (ROWS * ROWS) as usize] }
    }
    fn idx(r: i32, c: i32) -> usize {
        (r * ROWS + c) as usize
    }
    fn is_wall(&self, r: i32, c: i32) -> bool {
        if !in_bounds(r, c) { return true; }
        self.occ[Self::idx(r, c)]
    }
    fn set_wall(&mut self, r: i32, c: i32, v: bool) {
        if !in_bounds(r, c) { return; }
        self.occ[Self::idx(r, c)] = v;
    }
    fn clear(&mut self) {
        self.occ.fill(false);
    }
}

#[derive(Clone)]
struct SlamMap {
    logodds: Vec<f32>,
}
impl SlamMap {
    fn new() -> Self {
        Self { logodds: vec![0.0; (ROWS * ROWS) as usize] }
    }
    fn idx(r: i32, c: i32) -> usize {
        (r * ROWS + c) as usize
    }
    fn get(&self, r: i32, c: i32) -> f32 {
        if !in_bounds(r, c) { return 0.0; }
        self.logodds[Self::idx(r, c)]
    }
    fn add(&mut self, r: i32, c: i32, dv: f32) {
        if !in_bounds(r, c) { return; }
        let i = Self::idx(r, c);
        self.logodds[i] = clampf(self.logodds[i] + dv, L_MIN, L_MAX);
    }
    fn reset(&mut self) {
        self.logodds.fill(0.0);
    }
}

#[derive(Copy, Clone)]
struct RobotState {
    x: f32,
    y: f32,
    th: f32,
}

// ============================================================
// A* (unchanged)
// ============================================================

#[derive(Copy, Clone, Eq, PartialEq)]
struct AState {
    f: i32,
    pos: (i32, i32),
}
impl Ord for AState {
    fn cmp(&self, other: &Self) -> Ordering {
        other.f.cmp(&self.f).then_with(|| self.pos.cmp(&other.pos))
    }
}
impl PartialOrd for AState {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

fn astar_cost(state: &[i8], start: (i32, i32), goal: (i32, i32)) -> Option<Vec<(i32, i32)>> {
    let (sr, sc) = start;
    let (gr, gc) = goal;
    if !in_bounds(sr, sc) || !in_bounds(gr, gc) { return None; }

    let idx = |r: i32, c: i32| -> usize { (r * ROWS + c) as usize };

    if state[idx(sr, sc)] == 1 || state[idx(gr, gc)] == 1 { return None; }

    let h = |a: (i32, i32), b: (i32, i32)| -> i32 {
        (a.0 - b.0).abs() + (a.1 - b.1).abs()
    };

    let cell_cost = |r: i32, c: i32| -> Option<f32> {
        let v = state[idx(r, c)];
        if v == 1 { return None; }
        if v == 0 { return Some(1.0); }
        Some(UNKNOWN_COST)
    };

    let mut open = BinaryHeap::new();
    let mut came: HashMap<(i32, i32), Option<(i32, i32)>> = HashMap::new();
    let mut gscore: HashMap<(i32, i32), f32> = HashMap::new();

    open.push(AState { f: h(start, goal), pos: start });
    came.insert(start, None);
    gscore.insert(start, 0.0);

    let neigh = [(-1,0),(1,0),(0,-1),(0,1)];

    while let Some(AState { pos, .. }) = open.pop() {
        if pos == goal {
            let mut path = vec![];
            let mut cur = Some(goal);
            while let Some(p) = cur {
                path.push(p);
                cur = *came.get(&p).unwrap_or(&None);
            }
            path.reverse();
            return Some(path);
        }

        let gcur = *gscore.get(&pos).unwrap_or(&1e18);
        for (dr, dc) in neigh {
            let nb = (pos.0 + dr, pos.1 + dc);
            if !in_bounds(nb.0, nb.1) { continue; }
            let cst = match cell_cost(nb.0, nb.1) {
                Some(x) => x,
                None => continue,
            };
            let ng = gcur + cst;
            let best = *gscore.get(&nb).unwrap_or(&1e18);
            if ng < best {
                gscore.insert(nb, ng);
                came.insert(nb, Some(pos));
                let ff = ng + h(nb, goal) as f32;
                open.push(AState { f: ff.round() as i32, pos: nb });
            }
        }
    }

    None
}

fn find_frontiers(state: &[i8]) -> Vec<(i32, i32)> {
    let idx = |r: i32, c: i32| -> usize { (r * ROWS + c) as usize };
    let neigh = [(-1,0),(1,0),(0,-1),(0,1)];
    let mut front = vec![];

    for r in 0..ROWS {
        for c in 0..ROWS {
            if state[idx(r,c)] != -1 { continue; }
            for (dr,dc) in neigh {
                let rr = r + dr;
                let cc = c + dc;
                if in_bounds(rr, cc) && state[idx(rr,cc)] == 0 {
                    front.push((r,c));
                    break;
                }
            }
        }
    }
    front
}

// ============================================================
// LiDAR (FIX: returnăm și distanța "true" până la hit)
// ============================================================

fn lidar_scan(
    truth: &World,
    pose_true: RobotState,
    angles_rel: &[f32],
) -> (Vec<f32>, Vec<bool>, Vec<f32>) {
    let mut ranges_noisy = vec![0.0f32; angles_rel.len()];
    let mut hit = vec![false; angles_rel.len()];
    let mut ranges_true = vec![0.0f32; angles_rel.len()];

    for (i, a) in angles_rel.iter().enumerate() {
        let ang = pose_true.th + *a;
        let mut dist = 0.0;
        let mut hit_i = false;

        while dist < MAX_RANGE {
            dist += RAY_STEP;

            let xt = pose_true.x + dist * ang.cos();
            let yt = pose_true.y + dist * ang.sin();
            let (r, c) = to_cell(xt, yt);

            if !in_bounds(r, c) {
                break;
            }
            if truth.is_wall(r, c) {
                hit_i = true;
                break;
            }
        }

        // dist = distanța "fără zgomot" (cât a mers raycast-ul)
        ranges_true[i] = clampf(dist, 0.05, MAX_RANGE);

        // măsurătoare zgomotoasă (folosim pentru scan matching)
        let meas = dist + gaussian(RANGE_NOISE);
        ranges_noisy[i] = clampf(meas, 0.05, MAX_RANGE);
        hit[i] = hit_i;
    }

    (ranges_noisy, hit, ranges_true)
}

// ============================================================
// Bresenham + logodds update (FIX anti double wall)
// ============================================================

fn bresenham(r0: i32, c0: i32, r1: i32, c1: i32) -> Vec<(i32, i32)> {
    let mut cells = vec![];

    let dr = (r1 - r0).abs();
    let dc = (c1 - c0).abs();
    let sr = if r1 >= r0 { 1 } else { -1 };
    let sc = if c1 >= c0 { 1 } else { -1 };
    let mut r = r0;
    let mut c = c0;

    if dc > dr {
        let mut err = dc as f32 / 2.0;
        while c != c1 {
            cells.push((r, c));
            err -= dr as f32;
            if err < 0.0 {
                r += sr;
                err += dc as f32;
            }
            c += sc;
        }
    } else {
        let mut err = dr as f32 / 2.0;
        while r != r1 {
            cells.push((r, c));
            err -= dc as f32;
            if err < 0.0 {
                c += sc;
                err += dr as f32;
            }
            r += sr;
        }
    }
    cells.push((r1, c1));
    cells
}

fn update_logodds(
    map: &mut SlamMap,
    pose_est: RobotState,
    ranges_noisy: &[f32],
    ranges_true: &[f32],
    angles_rel: &[f32],
    hit_mask: &[bool],
) {
    let (r0, c0) = to_cell(pose_est.x, pose_est.y);
    if !in_bounds(r0, c0) { return; }

    for i in 0..ranges_noisy.len() {
        let is_hit = hit_mask[i];
        let a = angles_rel[i];

        // FIX #1: la HIT nu permitem ca endpoint-ul să treacă dincolo de distanța true
        let rng_map = if is_hit {
            ranges_noisy[i].min(ranges_true[i])
        } else {
            ranges_noisy[i]
        };

        let ang = pose_est.th + a;
        let xe = pose_est.x + rng_map * ang.cos();
        let ye = pose_est.y + rng_map * ang.sin();
        let (mut r1, mut c1) = to_cell(xe, ye);

        r1 = clampi(r1, 0, ROWS - 1);
        c1 = clampi(c1, 0, ROWS - 1);

        let line = bresenham(r0, c0, r1, c1);
        if line.len() < 2 { continue; }

        // FIX #2: free până la celula dinaintea endpoint-ului (și pentru hit și pentru no-hit)
        let free_cells = &line[..line.len() - 1];
        let d_free = if is_hit { L_FREE_HIT } else { L_FREE_NOHIT };

        for &(rr, cc) in free_cells {
            if map.get(rr, cc) < OCC_PROTECT {
                map.add(rr, cc, d_free);
            }
        }

        if is_hit {
            // Endpoint-ul propus (unde ar fi peretele)
            let (rr, cc) = *line.last().unwrap();

            // FIX #3: anti "double wall" / slip:
            // dacă endpoint-ul e deja foarte FREE, încercăm să marcăm OCC pe celula anterioară (spre robot)
            let v_end = map.get(rr, cc);

            if v_end <= -1.8 {
                // celula anterioară pe rază
                let (pr, pc) = line[line.len() - 2];
                if map.get(pr, pc) > -1.8 {
                    map.add(pr, pc, L_OCC);
                } else {
                    // prea inconsistent -> ignorăm acest hit ca să nu plantăm perete paralel
                }
            } else {
                map.add(rr, cc, L_OCC);
            }
        }
    }
}

// ============================================================
// logodds -> state (slam) + plan_state (soft+inflate)
// ============================================================

fn logodds_to_state(map: &SlamMap) -> Vec<i8> {
    let mut state = vec![-1i8; (ROWS * ROWS) as usize];
    for r in 0..ROWS {
        for c in 0..ROWS {
            let v = map.get(r, c);
            let idx = (r * ROWS + c) as usize;
            if v <= FREE_THR { state[idx] = 0; }
            if v >= OCC_THR { state[idx] = 1; }
        }
    }
    state
}

fn logodds_to_plan_state(map: &SlamMap) -> Vec<i8> {
    let mut state = vec![-1i8; (ROWS * ROWS) as usize];

    for r in 0..ROWS {
        for c in 0..ROWS {
            let v = map.get(r, c);
            let idx = (r * ROWS + c) as usize;
            if v <= FREE_THR { state[idx] = 0; }
        }
    }

    let mut occ = vec![false; (ROWS * ROWS) as usize];
    for r in 0..ROWS {
        for c in 0..ROWS {
            let idx = (r * ROWS + c) as usize;
            occ[idx] = map.get(r, c) >= SOFT_OCC_THR;
        }
    }

    let mut occ2 = occ.clone();
    for _ in 0..INFLATE_RAD {
        let prev = occ2.clone();
        for r in 0..ROWS {
            for c in 0..ROWS {
                let mut any = prev[(r*ROWS+c) as usize];
                for dr in -1..=1 {
                    for dc in -1..=1 {
                        if dr == 0 && dc == 0 { continue; }
                        let rr = r + dr;
                        let cc = c + dc;
                        if in_bounds(rr, cc) && prev[(rr*ROWS+cc) as usize] {
                            any = true;
                        }
                    }
                }
                occ2[(r*ROWS+c) as usize] = any;
            }
        }
    }

    for r in 0..ROWS {
        for c in 0..ROWS {
            if occ2[(r*ROWS+c) as usize] {
                state[(r*ROWS+c) as usize] = 1;
            }
        }
    }

    state
}

// ============================================================
// Scan matching (unchanged)
// ============================================================

fn build_likelihood_field(map: &SlamMap) -> Vec<f32> {
    let mut occ = vec![0.0f32; (ROWS * ROWS) as usize];
    for r in 0..ROWS {
        for c in 0..ROWS {
            if map.get(r,c) >= OCC_THR {
                occ[(r*ROWS+c) as usize] = 1.0;
            }
        }
    }

    let idx = |r: i32, c: i32| -> usize { (r*ROWS + c) as usize };
    let mut field = vec![0.0f32; (ROWS * ROWS) as usize];

    for r in 0..ROWS {
        for c in 0..ROWS {
            let get_occ = |rr: i32, cc: i32| -> f32 {
                if !in_bounds(rr, cc) { 0.0 } else { occ[idx(rr,cc)] }
            };

            let center = get_occ(r, c) * 4.0;
            let edges = (get_occ(r-1,c) + get_occ(r+1,c) + get_occ(r,c-1) + get_occ(r,c+1)) * 2.0;
            let corners = (get_occ(r-1,c-1) + get_occ(r-1,c+1) + get_occ(r+1,c-1) + get_occ(r+1,c+1)) * 1.0;

            let mut v = (center + edges + corners) / 16.0;
            let lo = clampf(map.get(r,c), 0.0, L_MAX);
            v += 0.03 * lo;
            field[idx(r,c)] = v;
        }
    }

    field
}

fn score_pose(map: &SlamMap, field: &[f32], x: f32, y: f32, th: f32, hits: &[(f32,f32)]) -> f32 {
    let ct = th.cos();
    let st = th.sin();

    let mut sum = 0.0;
    let mut free_pen = 0.0;

    for &(hx, hy) in hits {
        let px = x + ct*hx - st*hy;
        let py = y + st*hx + ct*hy;
        let mut rr = py as i32;
        let mut cc = px as i32;
        rr = clampi(rr, 0, ROWS-1);
        cc = clampi(cc, 0, ROWS-1);
        let id = (rr*ROWS+cc) as usize;

        sum += field[id];
        if map.get(rr,cc) <= FREE_THR {
            free_pen += 2.0;
        }
    }

    let m = hits.len().max(1) as f32;
    (sum - 0.15 * free_pen) / m
}

fn scan_match_correlative(
    map: &SlamMap,
    pose_pred: RobotState,
    ranges: &[f32],
    angles_rel: &[f32],
    hit_mask: &[bool],
    frame_idx: i32
) -> RobotState {
    if frame_idx <= BOOTSTRAP_FRAMES {
        return pose_pred;
    }

    let mut hits: Vec<(f32,f32)> = vec![];
    for (i, ((&r, &a), &h)) in ranges.iter().zip(angles_rel.iter()).zip(hit_mask.iter()).enumerate() {
        if !h { continue; }
        if r < 1.0 { continue; }
        if i % 2 != 0 { continue; }
        hits.push((r * a.cos(), r * a.sin()));
    }

    if hits.len() < MIN_HITS_FOR_MATCH {
        return pose_pred;
    }

    let field = build_likelihood_field(map);
    let pred_score = score_pose(map, &field, pose_pred.x, pose_pred.y, pose_pred.th, &hits);

    let dx1 = [-1.5,-1.0,-0.5,0.0,0.5,1.0,1.5];
    let dy1 = dx1;
    let dth1_deg: [f32; 7] = [-12.0, -8.0, -4.0, 0.0, 4.0, 8.0, 12.0];
    let dth1: Vec<f32> = dth1_deg.iter().map(|d| (*d).to_radians()).collect();

    let mut best = pose_pred;
    let mut best_score = -1e18f32;

    for dx in dx1 {
        for dy in dy1 {
            for &dth in &dth1 {
                let x = pose_pred.x + dx;
                let y = pose_pred.y + dy;
                let th = pose_pred.th + dth;
                if !(0.0 <= x && x <= (ROWS-1) as f32 && 0.0 <= y && y <= (ROWS-1) as f32) {
                    continue;
                }
                let mut sc = score_pose(map, &field, x, y, th, &hits);
                sc -= W_TRANS_PRIOR * (dx*dx + dy*dy) + W_ROT_PRIOR * (dth*dth);
                if sc > best_score {
                    best_score = sc;
                    best = RobotState { x, y, th };
                }
            }
        }
    }

    let x1 = best.x;
    let y1 = best.y;
    let th1 = best.th;

    let dx2 = [-0.30,-0.20,-0.10,0.0,0.10,0.20,0.30];
    let dy2 = dx2;
    let dth2_deg: [f32; 7] = [-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0];
    let dth2: Vec<f32> = dth2_deg.iter().map(|d| (*d).to_radians()).collect();

    let mut best2 = best;
    let mut best2_score = best_score;

    for dx in dx2 {
        for dy in dy2 {
            for &dth in &dth2 {
                let x = x1 + dx;
                let y = y1 + dy;
                let th = th1 + dth;
                if !(0.0 <= x && x <= (ROWS-1) as f32 && 0.0 <= y && y <= (ROWS-1) as f32) {
                    continue;
                }
                let mut sc = score_pose(map, &field, x, y, th, &hits);
                sc -= W_TRANS_PRIOR * (dx*dx + dy*dy) + W_ROT_PRIOR * (dth*dth);
                if sc > best2_score {
                    best2_score = sc;
                    best2 = RobotState { x, y, th };
                }
            }
        }
    }

    let dx = best2.x - pose_pred.x;
    let dy = best2.y - pose_pred.y;
    let dth = norm_angle(best2.th - pose_pred.th);

    if dx*dx + dy*dy > 1.25*1.25 { return pose_pred; }
    if dth.abs() > 22.0_f32.to_radians() { return pose_pred; }

    if (best2_score - pred_score) < MIN_MATCH_GAIN {
        pose_pred
    } else {
        RobotState { x: best2.x, y: best2.y, th: norm_angle(best2.th) }
    }
}

// ============================================================
// Robot motion + odom predict + controller
// ============================================================

fn collision_free(truth: &World, x: f32, y: f32) -> bool {
    let (r,c) = to_cell(x,y);
    if !in_bounds(r,c) { return false; }
    !truth.is_wall(r,c)
}

fn step_true_robot(truth: &World, robot: &mut RobotState, v: f32, w: f32) {
    let th = robot.th + w * DT;
    let x = robot.x + v * th.cos() * DT;
    let y = robot.y + v * th.sin() * DT;

    if collision_free(truth, x, y) {
        robot.x = x;
        robot.y = y;
        robot.th = norm_angle(th);
    } else {
        robot.th = norm_angle(th);
    }
}

fn odom_predict(est: &mut RobotState, v: f32, w: f32) {
    let v_n = v + gaussian(ODO_TRANS_STD);
    let w_n = w + gaussian(ODO_ROT_STD);

    let th = est.th + w_n * DT;
    let x = est.x + v_n * th.cos() * DT;
    let y = est.y + v_n * th.sin() * DT;

    est.x = clampf(x, 0.0, (ROWS - 1) as f32);
    est.y = clampf(y, 0.0, (ROWS - 1) as f32);
    est.th = norm_angle(th);
}

fn controller_to_waypoint(robot: &RobotState, wp: (f32,f32)) -> (f32, f32) {
    let (wx, wy) = wp;
    let dx = wx - robot.x;
    let dy = wy - robot.y;
    let desired = dy.atan2(dx);
    let err = norm_angle(desired - robot.th);
    let dist = (dx*dx + dy*dy).sqrt();

    let w = clampf(2.2 * err, -W_MAX, W_MAX);

    let v = if dist < 0.35 {
        0.0
    } else {
        if err.abs() < 0.50 { V_MAX } else { 0.65 }
    };

    (v, w)
}

// ============================================================
// Rendering helpers
// ============================================================

fn pix_from_cell(panel_left: (f32,f32), r: i32, c: i32) -> (f32,f32) {
    let (x0,y0) = panel_left;
    (x0 + c as f32 * CELL, y0 + r as f32 * CELL)
}

fn draw_grid_lines(panel_left: (f32,f32)) {
    let (x0,y0) = panel_left;
    for i in 0..=ROWS {
        let yy = y0 + i as f32 * CELL;
        draw_line(x0, yy, x0 + ROWS as f32 * CELL, yy, 1.0, GREY);
        let xx = x0 + i as f32 * CELL;
        draw_line(xx, y0, xx, y0 + ROWS as f32 * CELL, 1.0, GREY);
    }
}

fn draw_truth_panel(
    truth: &World,
    start: Option<(i32,i32)>,
    end: Option<(i32,i32)>,
    robot_true: &RobotState,
    truth_path_debug: Option<&Vec<(i32,i32)>>,
    panel_left: (f32,f32),
) {
    let (x0,y0) = panel_left;
    draw_rectangle(x0, y0, ROWS as f32 * CELL, ROWS as f32 * CELL, DARK);

    for r in 0..ROWS {
        for c in 0..ROWS {
            let col = if truth.is_wall(r,c) { BLACK } else { WHITE };
            let (px,py) = pix_from_cell(panel_left, r, c);
            draw_rectangle(px, py, CELL, CELL, col);
        }
    }

    if let Some((sr,sc)) = start {
        let (px,py) = pix_from_cell(panel_left, sr, sc);
        draw_rectangle(px, py, CELL, CELL, ORANGE);
    }
    if let Some((er,ec)) = end {
        let (px,py) = pix_from_cell(panel_left, er, ec);
        draw_rectangle(px, py, CELL, CELL, TURQUOISE);
    }

    if let Some(path) = truth_path_debug {
        for &(r,c) in path.iter() {
            let (px,py) = pix_from_cell(panel_left, r, c);
            draw_rectangle_lines(px, py, CELL, CELL, 2.0, rgb(210,200,120));
        }
    }

    let rx = x0 + robot_true.x * CELL;
    let ry = y0 + robot_true.y * CELL;
    draw_circle(rx, ry, (CELL/4.0).max(3.0), BLUE);
    let hx = rx + robot_true.th.cos() * CELL * 0.7;
    let hy = ry + robot_true.th.sin() * CELL * 0.7;
    draw_line(rx, ry, hx, hy, 2.0, BLUE);

    draw_grid_lines(panel_left);
}

fn draw_slam_panel(
    slam: &SlamMap,
    goal_rc: Option<(i32,i32)>,
    planned_path: Option<&Vec<(i32,i32)>>,
    traj: &VecDeque<(f32,f32)>,
    est: &RobotState,
    panel_left: (f32,f32),
) {
    let (x0,y0) = panel_left;
    draw_rectangle(x0, y0, ROWS as f32 * CELL, ROWS as f32 * CELL, DARK);

    let state = logodds_to_state(slam);
    for r in 0..ROWS {
        for c in 0..ROWS {
            let v = state[(r*ROWS+c) as usize];
            let col = if v == -1 {
                rgb(120,120,120)
            } else if v == 0 {
                WHITE
            } else {
                BLACK
            };
            let (px,py) = pix_from_cell(panel_left, r, c);
            draw_rectangle(px, py, CELL, CELL, col);
        }
    }

    if let Some((gr,gc)) = goal_rc {
        let (px,py) = pix_from_cell(panel_left, gr, gc);
        draw_rectangle_lines(px, py, CELL, CELL, 3.0, TURQUOISE);
    }

    if let Some(path) = planned_path {
        for &(r,c) in path.iter() {
            let (px,py) = pix_from_cell(panel_left, r, c);
            draw_rectangle_lines(px, py, CELL, CELL, 2.0, YELLOW);
        }
    }

    if traj.len() >= 2 {
        let mut prev: Option<(f32,f32)> = None;
        for &(x,y) in traj.iter() {
            let px = x0 + x * CELL;
            let py = y0 + y * CELL;
            if let Some((qx,qy)) = prev {
                draw_line(qx, qy, px, py, 2.0, GREEN);
            }
            prev = Some((px,py));
        }
    }

    let ex = x0 + est.x * CELL;
    let ey = y0 + est.y * CELL;
    draw_circle(ex, ey, (CELL/4.0).max(3.0), GREEN);
    let hx = ex + est.th.cos() * CELL * 0.7;
    let hy = ey + est.th.sin() * CELL * 0.7;
    draw_line(ex, ey, hx, hy, 2.0, GREEN);

    draw_grid_lines(panel_left);
}

// ============================================================
// Mouse mapping (left panel only)
// ============================================================

fn get_clicked_pos(pos: (f32,f32), panel_left: (f32,f32)) -> Option<(i32,i32)> {
    let (x0,y0) = panel_left;
    let (x,y) = pos;

    if !(x0 <= x && x < x0 + ROWS as f32 * CELL && y0 <= y && y < y0 + ROWS as f32 * CELL) {
        return None;
    }
    let c = ((x - x0) / CELL).floor() as i32;
    let r = ((y - y0) / CELL).floor() as i32;
    Some((r,c))
}

// ============================================================
// Main
// ============================================================

#[macroquad::main("2D LiDAR SLAM demo (Rust port)")]
async fn main() {
    request_new_screen_size(WIDTH, HEIGHT);

    let left_panel = (MARGIN, MARGIN);
    let right_panel = (MARGIN * 2.0 + PANEL_W, MARGIN);

    let mut truth = World::new();
    let mut slam = SlamMap::new();

    let mut start: Option<(i32,i32)> = None;
    let mut end: Option<(i32,i32)> = None;

    let mut slam_running = false;

    let mut robot_true = RobotState { x: 5.5, y: 5.5, th: 0.0 };
    let mut est = RobotState { x: robot_true.x, y: robot_true.y, th: robot_true.th };

    let mut traj: VecDeque<(f32,f32)> = VecDeque::with_capacity(2000);
    traj.push_back((est.x, est.y));

    let mut angles_rel = vec![0.0f32; NUM_RAYS];
    for i in 0..NUM_RAYS {
        angles_rel[i] = -std::f32::consts::PI
            + (2.0 * std::f32::consts::PI) * (i as f32) / (NUM_RAYS as f32);
    }

    let mut planned_path: Option<Vec<(i32,i32)>> = None;
    let mut truth_path_debug: Option<Vec<(i32,i32)>> = None;
    let mut path_idx: usize = 0;
    let mut frame: i32 = 0;
    let mut goal_rc: Option<(i32,i32)> = None;

    loop {
        if is_key_pressed(KeyCode::Escape) { break; }

        if is_key_pressed(KeyCode::C) {
            truth.clear();
            start = None;
            end = None;
            slam_running = false;

            slam.reset();
            est = RobotState { x: 5.5, y: 5.5, th: 0.0 };
            traj.clear();
            traj.push_back((est.x, est.y));
            robot_true = RobotState { x: 5.5, y: 5.5, th: 0.0 };

            planned_path = None;
            truth_path_debug = None;
            path_idx = 0;
            goal_rc = None;
            frame = 0;
        }

        if is_key_pressed(KeyCode::R) {
            slam_running = false;
            slam.reset();
            traj.clear();
            traj.push_back((est.x, est.y));
            planned_path = None;
            truth_path_debug = None;
            path_idx = 0;
            frame = 0;
        }

        if is_key_pressed(KeyCode::S) {
            if start.is_some() && end.is_some() {
                slam_running = !slam_running;
                if slam_running {
                    let (sr, sc) = start.unwrap();
                    let (sx, sy) = cell_center(sr, sc);

                    robot_true = RobotState { x: sx, y: sy, th: 0.0 };
                    est = RobotState { x: sx, y: sy, th: 0.0 };

                    traj.clear();
                    traj.push_back((est.x, est.y));

                    planned_path = None;
                    path_idx = 0;
                    frame = 0;
                    goal_rc = end;
                }
            }
        }

        if is_key_pressed(KeyCode::Space) {
            if !slam_running && start.is_some() && end.is_some() {
                let mut state_truth = vec![0i8; (ROWS*ROWS) as usize];
                for r in 0..ROWS {
                    for c in 0..ROWS {
                        state_truth[(r*ROWS+c) as usize] = if truth.is_wall(r,c) { 1 } else { 0 };
                    }
                }
                truth_path_debug = astar_cost(&state_truth, start.unwrap(), end.unwrap());
            }
        }

        // mouse edit
        if !slam_running {
            let mouse = mouse_position();
            let rc = get_clicked_pos(mouse, left_panel);

            if is_mouse_button_down(MouseButton::Left) {
                if let Some((r,c)) = rc {
                    if start.is_none() && Some((r,c)) != end && !truth.is_wall(r,c) {
                        start = Some((r,c));
                    } else if end.is_none() && Some((r,c)) != start && !truth.is_wall(r,c) {
                        end = Some((r,c));
                    } else if Some((r,c)) != start && Some((r,c)) != end {
                        truth.set_wall(r,c,true);
                    }
                }
            } else if is_mouse_button_down(MouseButton::Right) {
                if let Some((r,c)) = rc {
                    truth.set_wall(r,c,false);
                    if start == Some((r,c)) { start = None; }
                    if end == Some((r,c)) { end = None; }
                }
            }
        }

        // SLAM
        if slam_running && start.is_some() && end.is_some() {
            frame += 1;

            let need_replan = planned_path.is_none()
                || (frame % REPLAN_EVERY == 0)
                || (planned_path.as_ref().map(|p| path_idx >= p.len().saturating_sub(1)).unwrap_or(true));

            if need_replan {
                let state_est_plan = logodds_to_plan_state(&slam);

                let (sr, sc) = to_cell(robot_true.x, robot_true.y);
                let (gr, gc) = goal_rc.unwrap();

                let mut p = astar_cost(&state_est_plan, (sr, sc), (gr, gc));

                if p.is_none() {
                    let mut fronts = find_frontiers(&state_est_plan);
                    fronts.sort_by_key(|(r,c)| (r - sr).abs() + (c - sc).abs());

                    let mut found: Option<Vec<(i32,i32)>> = None;
                    for f in fronts.iter().take(40) {
                        if let Some(try_p) = astar_cost(&state_est_plan, (sr, sc), *f) {
                            if try_p.len() > 1 {
                                found = Some(try_p);
                                break;
                            }
                        }
                    }
                    p = found;
                }

                planned_path = p;
                path_idx = 0;
            }

            let wp = if let Some(ref p) = planned_path {
                if p.len() > 1 {
                    while path_idx < p.len().saturating_sub(1) {
                        let (r,c) = p[path_idx];
                        let (wx,wy) = cell_center(r,c);
                        let d = ((robot_true.x - wx).powi(2) + (robot_true.y - wy).powi(2)).sqrt();
                        if d < 0.55 { path_idx += 1; } else { break; }
                    }
                    let (r,c) = p[path_idx.min(p.len()-1)];
                    cell_center(r,c)
                } else {
                    (robot_true.x + robot_true.th.cos(), robot_true.y + robot_true.th.sin())
                }
            } else {
                (robot_true.x + robot_true.th.cos(), robot_true.y + robot_true.th.sin())
            };

            let (v_cmd, w_cmd) = controller_to_waypoint(&robot_true, wp);

            step_true_robot(&truth, &mut robot_true, v_cmd, w_cmd);

            // FIX: primim și ranges_true
            let (ranges_noisy, hit_mask, ranges_true) = lidar_scan(&truth, robot_true, &angles_rel);

            odom_predict(&mut est, v_cmd, w_cmd);
            let pose_pred = est;

            let corr = scan_match_correlative(&slam, pose_pred, &ranges_noisy, &angles_rel, &hit_mask, frame);
            est.x = clampf(corr.x, 0.0, (ROWS-1) as f32);
            est.y = clampf(corr.y, 0.0, (ROWS-1) as f32);
            est.th = norm_angle(corr.th);

            // FIX: map update folosește și ranges_true
            update_logodds(&mut slam, est, &ranges_noisy, &ranges_true, &angles_rel, &hit_mask);

            traj.push_back((est.x, est.y));
            while traj.len() > 2000 { traj.pop_front(); }

            let (tr, tc) = to_cell(robot_true.x, robot_true.y);
            if (tr, tc) == goal_rc.unwrap() {
                slam_running = false;
            }
        }

        // draw
        clear_background(rgb(18,18,18));
        draw_text("Real World (Ground Truth)", left_panel.0, 16.0, 20.0, WHITE);
        draw_text("Harta SLAM (Occupancy Grid)", right_panel.0, 16.0, 20.0, WHITE);

        let status = if slam_running { "RUNNING" } else { "EDIT" };
        let help = format!("Mode: {status} | LeftClick: Start/End/Wall | RightClick: Erase | S: start/stop | R: reset SLAM | C: clear | SPACE: truth A*");
        draw_text(&help, MARGIN, HEIGHT - 10.0, 16.0, rgb(200,200,200));

        draw_truth_panel(
            &truth,
            start,
            end,
            &robot_true,
            if slam_running { None } else { truth_path_debug.as_ref() },
            left_panel,
        );

        draw_slam_panel(
            &slam,
            goal_rc,
            planned_path.as_ref(),
            &traj,
            &est,
            right_panel,
        );

        next_frame().await;
    }
}
