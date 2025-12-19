import pygame
import math
import numpy as np
from collections import deque
from dataclasses import dataclass


pygame.init()
pygame.display.set_caption("2D LiDAR SLAM demo (correlative scan matching + log-odds)")

ROWS = 60
PANEL_W = 700
MARGIN = 20
WIDTH = PANEL_W * 2 + MARGIN * 3
HEIGHT = PANEL_W + MARGIN * 2
WIN = pygame.display.set_mode((WIDTH, HEIGHT))

CELL = PANEL_W // ROWS

FONT = pygame.font.SysFont("consolas", 16)
FONT_SM = pygame.font.SysFont("consolas", 14)

WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
GREY = (140, 140, 140)
DARK = (30, 30, 30)
BLUE = (60, 110, 255)
GREEN = (0, 180, 70)
YELLOW = (240, 220, 90)
ORANGE = (255, 165, 0)
TURQUOISE = (64, 224, 208)




NUM_RAYS = 180
MAX_RANGE = 16.0
RAY_STEP = 0.10
RANGE_NOISE = 0.015


DT = 0.10
V_MAX = 2.0
W_MAX = 2.6


ODO_TRANS_STD = 0.015
ODO_ROT_STD = math.radians(0.6)


L_OCC = 0.95
L_FREE_HIT = -0.20
L_FREE_NOHIT = -0.08
L_MIN, L_MAX = -5.0, 5.0


OCC_THR = 0.70
FREE_THR = -0.50


OCC_PROTECT = 2.0


BOOTSTRAP_FRAMES = 25
MIN_HITS_FOR_MATCH = 18
MIN_MATCH_GAIN = 0.010
W_TRANS_PRIOR = 0.35
W_ROT_PRIOR = 0.08


UNKNOWN_COST = 8.0
REPLAN_EVERY = 12


SOFT_OCC_THR = 0.35
INFLATE_RAD = 1


def clamp(x, a, b):
    return a if x < a else b if x > b else x

def norm_angle(th):

    return ((th + math.pi) % (2 * math.pi)) - math.pi

def to_cell(x, y):
    return int(y), int(x)

def in_bounds(r, c):
    return 0 <= r < ROWS and 0 <= c < ROWS

def cell_center(r, c):
    return float(c) + 0.5, float(r) + 0.5

def pix_from_cell(panel_left, r, c):
    x0, y0 = panel_left
    return x0 + c * CELL, y0 + r * CELL

def draw_text(surface, text, x, y, color=WHITE, small=False):
    f = FONT_SM if small else FONT
    surface.blit(f.render(text, True, color), (x, y))


class Spot:
    def __init__(self, row, col):
        self.row = row
        self.col = col
        self.color = WHITE

    def get_pos(self):
        return self.row, self.col

    def is_barrier(self):
        return self.color == BLACK

    def reset(self):
        self.color = WHITE

    def make_start(self):
        self.color = ORANGE

    def make_end(self):
        self.color = TURQUOISE

    def make_barrier(self):
        self.color = BLACK

def make_grid():
    return [[Spot(r, c) for c in range(ROWS)] for r in range(ROWS)]

def grid_to_truth(grid):
    truth = np.zeros((ROWS, ROWS), dtype=np.uint8)
    for r in range(ROWS):
        for c in range(ROWS):
            truth[r, c] = 1 if grid[r][c].is_barrier() else 0
    return truth


def astar_cost(state, start, goal):
    """
    state: int8 map: -1 unknown, 0 liber, 1 ocupat
    returnează: listă path de (r,c) incluzând start & goal sau None
    """
    sr, sc = start
    gr, gc = goal
    if not in_bounds(sr, sc) or not in_bounds(gr, gc):
        return None
    if state[sr, sc] == 1 or state[gr, gc] == 1:
        return None

    def h(a, b):
        return abs(a[0] - b[0]) + abs(a[1] - b[1])

    def cost(rc):
        r, c = rc
        if state[r, c] == 1:
            return None
        if state[r, c] == 0:
            return 1.0
        return float(UNKNOWN_COST)

    import heapq
    openq = []
    heapq.heappush(openq, (h(start, goal), 0.0, start))
    came = {start: None}
    gscore = {start: 0.0}

    neigh = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    while openq:
        _, g, cur = heapq.heappop(openq)
        if cur == goal:
            path = []
            x = cur
            while x is not None:
                path.append(x)
                x = came[x]
            path.reverse()
            return path

        for dr, dc in neigh:
            nb = (cur[0] + dr, cur[1] + dc)
            if not in_bounds(nb[0], nb[1]):
                continue
            cst = cost(nb)
            if cst is None:
                continue
            ng = g + cst
            if nb not in gscore or ng < gscore[nb]:
                gscore[nb] = ng
                came[nb] = cur
                heapq.heappush(openq, (ng + h(nb, goal), ng, nb))

    return None

def find_frontiers(state):
    front = []
    neigh = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    for r in range(ROWS):
        for c in range(ROWS):
            if state[r, c] != -1:
                continue
            for dr, dc in neigh:
                rr, cc = r + dr, c + dc
                if in_bounds(rr, cc) and state[rr, cc] == 0:
                    front.append((r, c))
                    break
    return front


def lidar_scan(truth, pose_true, angles_rel):
    """
    Returnează:
      ranges[N], hit_mask[N] (True dacă a lovit un perete)
    """
    x, y, th = pose_true
    ranges = np.zeros(len(angles_rel), dtype=np.float32)
    hit = np.zeros(len(angles_rel), dtype=np.bool_)

    for i, a in enumerate(angles_rel):
        ang = th + float(a)
        dist = 0.0
        hit_i = False
        while dist < MAX_RANGE:
            dist += RAY_STEP
            xt = x + dist * math.cos(ang)
            yt = y + dist * math.sin(ang)
            r, c = to_cell(xt, yt)
            if not in_bounds(r, c):
                break
            if truth[r, c] == 1:
                hit_i = True
                break

        meas = dist + np.random.normal(0.0, RANGE_NOISE)
        ranges[i] = float(clamp(meas, 0.05, MAX_RANGE))
        hit[i] = hit_i

    return ranges, hit


def bresenham(r0, c0, r1, c1):
    cells = []
    dr = abs(r1 - r0)
    dc = abs(c1 - c0)
    sr = 1 if r1 >= r0 else -1
    sc = 1 if c1 >= c0 else -1
    r, c = r0, c0

    if dc > dr:
        err = dc / 2.0
        while c != c1:
            cells.append((r, c))
            err -= dr
            if err < 0:
                r += sr
                err += dc
            c += sc
    else:
        err = dr / 2.0
        while r != r1:
            cells.append((r, c))
            err -= dc
            if err < 0:
                c += sc
                err += dr
            r += sr
    cells.append((r1, c1))
    return cells

def update_logodds(logodds, pose_est, ranges, angles_rel, hit_mask):
    x, y, th = pose_est
    r0, c0 = to_cell(x, y)
    if not in_bounds(r0, c0):
        return

    for rng, a, is_hit in zip(ranges, angles_rel, hit_mask):
        ang = th + float(a)
        xe = x + float(rng) * math.cos(ang)
        ye = y + float(rng) * math.sin(ang)
        r1, c1 = to_cell(xe, ye)
        r1 = int(clamp(r1, 0, ROWS - 1))
        c1 = int(clamp(c1, 0, ROWS - 1))

        line = bresenham(r0, c0, r1, c1)
        if len(line) < 2:
            continue

        if is_hit:
            free_cells = line[:-2] if len(line) > 2 else line[:-1]
            d_free = L_FREE_HIT
        else:
            free_cells = line[:-1]
            d_free = L_FREE_NOHIT


        for rr, cc in free_cells:
            if logodds[rr, cc] < OCC_PROTECT:
                logodds[rr, cc] = float(clamp(logodds[rr, cc] + d_free, L_MIN, L_MAX))

        if is_hit:
            rr, cc = line[-1]
            logodds[rr, cc] = float(clamp(logodds[rr, cc] + L_OCC, L_MIN, L_MAX))

def logodds_to_state(logodds):
    state = np.full((ROWS, ROWS), -1, dtype=np.int8)
    state[logodds <= FREE_THR] = 0
    state[logodds >= OCC_THR] = 1
    return state

def logodds_to_plan_state(logodds):
    state = np.full((ROWS, ROWS), -1, dtype=np.int8)
    state[logodds <= FREE_THR] = 0

    occ = (logodds >= SOFT_OCC_THR)
    occ2 = occ.copy()

    for _ in range(INFLATE_RAD):
        p = np.pad(occ2, 1, mode="constant", constant_values=False)
        occ2 = (
            p[1:-1, 1:-1] | p[0:-2, 1:-1] | p[2:, 1:-1] | p[1:-1, 0:-2] | p[1:-1, 2:] |
            p[0:-2, 0:-2] | p[0:-2, 2:] | p[2:, 0:-2] | p[2:, 2:]
        )

    state[occ2] = 1
    return state


def build_likelihood_field(logodds):
    occ = (logodds >= OCC_THR).astype(np.float32)
    p = np.pad(occ, ((1, 1), (1, 1)), mode="constant", constant_values=0.0)
    center = p[1:-1, 1:-1] * 4.0
    edges = (p[0:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, 0:-2] + p[1:-1, 2:]) * 2.0
    corners = (p[0:-2, 0:-2] + p[0:-2, 2:] + p[2:, 0:-2] + p[2:, 2:]) * 1.0
    field = (center + edges + corners) / 16.0
    field = field + 0.03 * np.clip(logodds, 0.0, L_MAX)
    return field.astype(np.float32)

def scan_match_correlative(logodds, pose_pred, ranges, angles_rel, hit_mask, frame_idx):
    if frame_idx <= BOOTSTRAP_FRAMES:
        return pose_pred


    hits = []
    for r, a, h in zip(ranges, angles_rel, hit_mask):
        if not h:
            continue
        ar = float(a)
        rr = float(r)
        hits.append((rr * math.cos(ar), rr * math.sin(ar)))

    if len(hits) < MIN_HITS_FOR_MATCH:
        return pose_pred

    hits = np.array(hits, dtype=np.float32)
    M = hits.shape[0]

    field = build_likelihood_field(logodds)

    def score_pose(x, y, th):
        ct = math.cos(th)
        st = math.sin(th)

        px = x + ct * hits[:, 0] - st * hits[:, 1]
        py = y + st * hits[:, 0] + ct * hits[:, 1]

        rr = np.clip(py.astype(np.int32), 0, ROWS - 1)
        cc = np.clip(px.astype(np.int32), 0, ROWS - 1)

        sc = float(field[rr, cc].sum())
        free_mask = (logodds[rr, cc] <= FREE_THR)
        sc -= 0.15 * float(free_mask.sum())

        return sc / float(M)

    x0, y0, th0 = pose_pred
    pred_score = score_pose(x0, y0, th0)


    DX1 = [-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5]
    DY1 = DX1
    DTH1 = [math.radians(a) for a in (-12, -8, -4, 0, 4, 8, 12)]

    best = pose_pred
    best_score = -1e18
    for dx in DX1:
        for dy in DY1:
            for dth in DTH1:
                x = x0 + dx
                y = y0 + dy
                th = th0 + dth
                if not (0.0 <= x <= ROWS - 1 and 0.0 <= y <= ROWS - 1):
                    continue
                sc = score_pose(x, y, th)
                sc -= W_TRANS_PRIOR * (dx * dx + dy * dy) + W_ROT_PRIOR * (dth * dth)
                if sc > best_score:
                    best_score = sc
                    best = (x, y, th)


    x1, y1, th1 = best
    DX2 = [-0.30, -0.20, -0.10, 0.0, 0.10, 0.20, 0.30]
    DY2 = DX2
    DTH2 = [math.radians(a) for a in (-3, -2, -1, 0, 1, 2, 3)]

    best2 = best
    best2_score = best_score
    for dx in DX2:
        for dy in DY2:
            for dth in DTH2:
                x = x1 + dx
                y = y1 + dy
                th = th1 + dth
                if not (0.0 <= x <= ROWS - 1 and 0.0 <= y <= ROWS - 1):
                    continue
                sc = score_pose(x, y, th)
                sc -= W_TRANS_PRIOR * (dx * dx + dy * dy) + W_ROT_PRIOR * (dth * dth)
                if sc > best2_score:
                    best2_score = sc
                    best2 = (x, y, th)


    if (best2_score - pred_score) < MIN_MATCH_GAIN:
        return pose_pred

    return best2


@dataclass
class RobotState:
    x: float
    y: float
    th: float

@dataclass
class SlamState:
    logodds: np.ndarray
    est: RobotState
    traj: deque

def collision_free(truth, x, y):
    r, c = to_cell(x, y)
    if not in_bounds(r, c):
        return False
    return truth[r, c] == 0

def step_true_robot(truth, robot, v, w):

    th = robot.th + w * DT
    x = robot.x + v * math.cos(th) * DT
    y = robot.y + v * math.sin(th) * DT

    if collision_free(truth, x, y):
        robot.x, robot.y, robot.th = x, y, norm_angle(th)
    else:
        robot.th = norm_angle(th)

def odom_predict(est, v, w):
    v_n = v + np.random.normal(0.0, ODO_TRANS_STD)
    w_n = w + np.random.normal(0.0, ODO_ROT_STD)
    th = est.th + w_n * DT
    x = est.x + v_n * math.cos(th) * DT
    y = est.y + v_n * math.sin(th) * DT
    est.x = clamp(x, 0.0, ROWS - 1.0)
    est.y = clamp(y, 0.0, ROWS - 1.0)
    est.th = norm_angle(th)

def controller_to_waypoint(robot, wp):
    wx, wy = wp
    dx = wx - robot.x
    dy = wy - robot.y
    desired = math.atan2(dy, dx)
    err = norm_angle(desired - robot.th)
    dist = math.hypot(dx, dy)

    w = clamp(2.2 * err, -W_MAX, W_MAX)

    if dist < 0.35:
        v = 0.0
    else:
        v = V_MAX if abs(err) < 0.50 else 0.65

    return v, w

def draw_grid_lines(panel_left):
    x0, y0 = panel_left
    for i in range(ROWS + 1):
        pygame.draw.line(WIN, GREY, (x0, y0 + i * CELL), (x0 + ROWS * CELL, y0 + i * CELL), 1)
        pygame.draw.line(WIN, GREY, (x0 + i * CELL, y0), (x0 + i * CELL, y0 + ROWS * CELL), 1)

def draw_truth_panel(grid, start, end, robot_true, path_cells, panel_left):
    x0, y0 = panel_left
    pygame.draw.rect(WIN, DARK, (x0, y0, ROWS * CELL, ROWS * CELL))

    for r in range(ROWS):
        for c in range(ROWS):
            col = BLACK if grid[r][c].is_barrier() else WHITE
            pygame.draw.rect(WIN, col, (*pix_from_cell(panel_left, r, c), CELL, CELL))

    if start:
        r, c = start.get_pos()
        pygame.draw.rect(WIN, ORANGE, (*pix_from_cell(panel_left, r, c), CELL, CELL))
    if end:
        r, c = end.get_pos()
        pygame.draw.rect(WIN, TURQUOISE, (*pix_from_cell(panel_left, r, c), CELL, CELL))

    if path_cells:
        for (r, c) in path_cells:
            pygame.draw.rect(WIN, (210, 200, 120), (*pix_from_cell(panel_left, r, c), CELL, CELL), 2)

    rx = x0 + robot_true.x * CELL
    ry = y0 + robot_true.y * CELL
    pygame.draw.circle(WIN, BLUE, (int(rx), int(ry)), max(3, CELL // 4))
    hx = rx + math.cos(robot_true.th) * CELL * 0.7
    hy = ry + math.sin(robot_true.th) * CELL * 0.7
    pygame.draw.line(WIN, BLUE, (rx, ry), (hx, hy), 2)

    draw_grid_lines(panel_left)

def draw_slam_panel(slam, goal_rc, planned_path, panel_left):
    x0, y0 = panel_left
    pygame.draw.rect(WIN, DARK, (x0, y0, ROWS * CELL, ROWS * CELL))

    state = logodds_to_state(slam.logodds)
    for r in range(ROWS):
        for c in range(ROWS):
            v = state[r, c]
            if v == -1:
                col = (120, 120, 120)
            elif v == 0:
                col = WHITE
            else:
                col = BLACK
            pygame.draw.rect(WIN, col, (*pix_from_cell(panel_left, r, c), CELL, CELL))

    if goal_rc:
        gr, gc = goal_rc
        pygame.draw.rect(WIN, TURQUOISE, (*pix_from_cell(panel_left, gr, gc), CELL, CELL), 3)

    if planned_path:
        for r, c in planned_path:
            pygame.draw.rect(WIN, YELLOW, (*pix_from_cell(panel_left, r, c), CELL, CELL), 2)

    if len(slam.traj) >= 2:
        pts = [(x0 + x * CELL, y0 + y * CELL) for (x, y) in slam.traj]
        pygame.draw.lines(WIN, GREEN, False, pts, 2)

    ex = x0 + slam.est.x * CELL
    ey = y0 + slam.est.y * CELL
    pygame.draw.circle(WIN, GREEN, (int(ex), int(ey)), max(3, CELL // 4))
    hx = ex + math.cos(slam.est.th) * CELL * 0.7
    hy = ey + math.sin(slam.est.th) * CELL * 0.7
    pygame.draw.line(WIN, GREEN, (ex, ey), (hx, hy), 2)

    draw_grid_lines(panel_left)

def get_clicked_pos(pos, panel_left):
    x0, y0 = panel_left
    x, y = pos
    if not (x0 <= x < x0 + ROWS * CELL and y0 <= y < y0 + ROWS * CELL):
        return None
    c = (x - x0) // CELL
    r = (y - y0) // CELL
    return int(r), int(c)

def main():
    grid = make_grid()
    start = None
    end = None

    left_panel = (MARGIN, MARGIN)
    right_panel = (MARGIN * 2 + PANEL_W, MARGIN)

    slam_running = False
    truth = grid_to_truth(grid)

    robot_true = RobotState(5.5, 5.5, 0.0)
    slam = SlamState(
        logodds=np.zeros((ROWS, ROWS), dtype=np.float32),
        est=RobotState(robot_true.x, robot_true.y, robot_true.th),
        traj=deque(maxlen=2000),
    )
    slam.traj.append((slam.est.x, slam.est.y))

    angles_rel = np.linspace(-math.pi, math.pi, NUM_RAYS, endpoint=False).astype(np.float32)

    planned_path = None
    truth_path_debug = None
    path_idx = 0
    frame = 0
    goal_rc = None

    clock = pygame.time.Clock()
    run = True

    while run:
        clock.tick(60)

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                run = False
                break

            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_c:
                    grid = make_grid()
                    start = None
                    end = None
                    slam_running = False
                    truth = grid_to_truth(grid)

                    slam.logodds.fill(0.0)
                    slam.est = RobotState(5.5, 5.5, 0.0)
                    slam.traj.clear()
                    slam.traj.append((slam.est.x, slam.est.y))
                    robot_true = RobotState(5.5, 5.5, 0.0)

                    planned_path = None
                    truth_path_debug = None
                    path_idx = 0
                    goal_rc = None
                    frame = 0

                if event.key == pygame.K_r:
                    slam_running = False
                    slam.logodds.fill(0.0)
                    slam.traj.clear()
                    slam.traj.append((slam.est.x, slam.est.y))
                    planned_path = None
                    truth_path_debug = None
                    path_idx = 0
                    frame = 0

                if event.key == pygame.K_s:
                    if start and end:
                        slam_running = not slam_running
                        if slam_running:
                            sr, sc = start.get_pos()
                            sx, sy = cell_center(sr, sc)

                            robot_true = RobotState(sx, sy, 0.0)
                            slam.est = RobotState(sx, sy, 0.0)
                            slam.traj.clear()
                            slam.traj.append((slam.est.x, slam.est.y))

                            planned_path = None
                            path_idx = 0
                            frame = 0
                            truth = grid_to_truth(grid)
                            goal_rc = end.get_pos()

                if event.key == pygame.K_SPACE:
                    if start and end:
                        truth = grid_to_truth(grid)
                        state_truth = np.where(truth == 1, 1, 0).astype(np.int8)
                        truth_path_debug = astar_cost(state_truth, start.get_pos(), end.get_pos())


        if not slam_running:
            if pygame.mouse.get_pressed()[0]:
                pos = pygame.mouse.get_pos()
                rc = get_clicked_pos(pos, left_panel)
                if rc:
                    r, c = rc
                    spot = grid[r][c]
                    if not start and spot != end:
                        start = spot
                        start.make_start()
                    elif not end and spot != start:
                        end = spot
                        end.make_end()
                    elif spot != start and spot != end:
                        spot.make_barrier()
                    truth = grid_to_truth(grid)

            elif pygame.mouse.get_pressed()[2]:
                pos = pygame.mouse.get_pos()
                rc = get_clicked_pos(pos, left_panel)
                if rc:
                    r, c = rc
                    spot = grid[r][c]
                    spot.reset()
                    if spot == start:
                        start = None
                    elif spot == end:
                        end = None
                    truth = grid_to_truth(grid)


        if slam_running and start and end:
            frame += 1

            if (planned_path is None) or (frame % REPLAN_EVERY == 0) or (path_idx >= (len(planned_path) if planned_path else 0) - 1):
                state_est_plan = logodds_to_plan_state(slam.logodds)
                sr, sc = to_cell(slam.est.x, slam.est.y)
                gr, gc = goal_rc

                p = astar_cost(state_est_plan, (sr, sc), (gr, gc))
                if p is None:
                    fronts = find_frontiers(state_est_plan)
                    fronts.sort(key=lambda rc: abs(rc[0] - sr) + abs(rc[1] - sc))
                    p = None
                    for f in fronts[:40]:
                        p_try = astar_cost(state_est_plan, (sr, sc), f)
                        if p_try is not None and len(p_try) > 1:
                            p = p_try
                            break
                planned_path = p
                path_idx = 0

            if planned_path and len(planned_path) > 1:
                while path_idx < len(planned_path) - 1:
                    r, c = planned_path[path_idx]
                    wx, wy = cell_center(r, c)
                    if math.hypot(slam.est.x - wx, slam.est.y - wy) < 0.55:
                        path_idx += 1
                    else:
                        break
                r, c = planned_path[min(path_idx, len(planned_path) - 1)]
                wp = cell_center(r, c)
            else:
                wp = (slam.est.x + math.cos(slam.est.th), slam.est.y + math.sin(slam.est.th))

            v_cmd, w_cmd = controller_to_waypoint(slam.est, wp)

            step_true_robot(truth, robot_true, v_cmd, w_cmd)

            ranges, hit_mask = lidar_scan(truth, (robot_true.x, robot_true.y, robot_true.th), angles_rel)

            odom_predict(slam.est, v_cmd, w_cmd)
            pose_pred = (slam.est.x, slam.est.y, slam.est.th)

            x_corr, y_corr, th_corr = scan_match_correlative(
                slam.logodds, pose_pred, ranges, angles_rel, hit_mask, frame
            )
            slam.est.x = clamp(x_corr, 0.0, ROWS - 1.0)
            slam.est.y = clamp(y_corr, 0.0, ROWS - 1.0)
            slam.est.th = norm_angle(th_corr)

            update_logodds(slam.logodds, (slam.est.x, slam.est.y, slam.est.th), ranges, angles_rel, hit_mask)

            slam.traj.append((slam.est.x, slam.est.y))

            tr, tc = to_cell(robot_true.x, robot_true.y)
            if (tr, tc) == goal_rc:
                slam_running = False

        WIN.fill((18, 18, 18))
        draw_text(WIN, "Real World (Ground Truth)", left_panel[0], 4, WHITE)
        draw_text(WIN, "Harta SLAM (Occupancy Grid)", right_panel[0], 4, WHITE)

        status = "RUNNING" if slam_running else "EDIT"
        draw_text(
            WIN,
            "Mode: {} | LeftClick: Start/End/Wall | RightClick: Erase | S: start/stop | R: reset SLAM | C: clear | SPACE: truth A*".format(status),
            MARGIN,
            HEIGHT - 18,
            (200, 200, 200),
            small=True,
        )
        if slam_running:
            draw_text(
                WIN,
                "Frame: {} | OCC_THR={:.2f} | UNKNOWN_COST={:.1f} | Inflate={} | Rays={}".format(
                    frame, OCC_THR, UNKNOWN_COST, INFLATE_RAD, NUM_RAYS
                ),
                MARGIN,
                HEIGHT - 38,
                (180, 180, 180),
                small=True,
            )

        draw_truth_panel(
            grid=grid,
            start=start,
            end=end,
            robot_true=robot_true,
            path_cells=truth_path_debug if not slam_running else None,
            panel_left=left_panel,
        )

        draw_slam_panel(
            slam=slam,
            goal_rc=goal_rc if end else None,
            planned_path=planned_path,
            panel_left=right_panel,
        )

        pygame.display.update()

    pygame.quit()

if __name__ == "__main__":
    main()
