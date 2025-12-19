// src/lidar_driver.rs

pub struct LidarDriver {
    pub _port: String,
    pub num_rays: usize,
}

impl LidarDriver {
    pub fn new(port: &str) -> Self {
        Self {
            _port: port.to_string(),
            num_rays: 90,
        }
    }

    /// Simulare scan LiDAR cu range variabil (ca să nu iasă cerc perfect)
    pub fn read_scan(&self) -> Vec<(f32, f32)> {
        let mut scan_data = Vec::with_capacity(self.num_rays);

        for i in 0..self.num_rays {
            let angle = (i as f32) * (2.0 * std::f32::consts::PI / self.num_rays as f32);

            // Range variabil (debug)
            let range = 5.0 + 1.5 * (3.0 * angle).sin();

            let x = range * angle.cos();
            let y = range * angle.sin();

            scan_data.push((x, y));
        }

        scan_data
    }
}
