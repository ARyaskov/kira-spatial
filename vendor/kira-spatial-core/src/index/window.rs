use crate::index::GridIndex;

#[derive(Debug, Clone)]
pub struct WindowIter<'a> {
    pub(crate) grid: &'a GridIndex,
    pub(crate) gx0: i32,
    pub(crate) gy0: i32,
    pub(crate) gx1: i32,
    pub(crate) gy1: i32,
    pub(crate) cur_gx: i32,
    pub(crate) cur_gy: i32,
    pub(crate) include_masked: bool,
}

impl<'a> WindowIter<'a> {
    pub(crate) fn empty(grid: &'a GridIndex) -> Self {
        Self {
            grid,
            gx0: 0,
            gy0: 0,
            gx1: 0,
            gy1: 0,
            cur_gx: 0,
            cur_gy: 0,
            include_masked: false,
        }
    }
}

impl<'a> Iterator for WindowIter<'a> {
    type Item = u32;

    fn next(&mut self) -> Option<Self::Item> {
        debug_assert!(self.cur_gy >= self.gy0);
        while self.cur_gy < self.gy1 {
            if self.cur_gx >= self.gx1 {
                self.cur_gx = self.gx0;
                self.cur_gy += 1;
                continue;
            }

            let gx = self.cur_gx;
            let gy = self.cur_gy;
            self.cur_gx += 1;

            if let Some(bin_id) = self.grid.bin_at_with_mask(gx, gy, self.include_masked) {
                return Some(bin_id);
            }
        }

        None
    }
}

impl GridIndex {
    pub fn iter_rect_gxgy(
        &self,
        gx0: i32,
        gy0: i32,
        gx1: i32,
        gy1: i32,
        include_masked: bool,
    ) -> WindowIter<'_> {
        let bounds_x0 = gx0.max(0).min(self.spec().width as i32);
        let bounds_y0 = gy0.max(0).min(self.spec().height as i32);
        let bounds_x1 = gx1.max(0).min(self.spec().width as i32);
        let bounds_y1 = gy1.max(0).min(self.spec().height as i32);

        if bounds_x0 >= bounds_x1 || bounds_y0 >= bounds_y1 {
            return WindowIter::empty(self);
        }

        WindowIter {
            grid: self,
            gx0: bounds_x0,
            gy0: bounds_y0,
            gx1: bounds_x1,
            gy1: bounds_y1,
            cur_gx: bounds_x0,
            cur_gy: bounds_y0,
            include_masked,
        }
    }

    pub fn iter_radius(&self, bin_id: u32, r_cells: u32, include_masked: bool) -> WindowIter<'_> {
        let Ok((gx, gy)) = self.grid_coord_of_bin(bin_id) else {
            return WindowIter::empty(self);
        };

        let r = r_cells as i32;
        self.iter_rect_gxgy(
            gx as i32 - r,
            gy as i32 - r,
            gx as i32 + r + 1,
            gy as i32 + r + 1,
            include_masked,
        )
    }

    pub fn neighbors_4(&self, bin_id: u32) -> [Option<u32>; 4] {
        let Ok((gx, gy)) = self.grid_coord_of_bin(bin_id) else {
            return [None, None, None, None];
        };
        let gx = gx as i32;
        let gy = gy as i32;

        [
            self.bin_at_with_mask(gx, gy - 1, false), // N
            self.bin_at_with_mask(gx + 1, gy, false), // E
            self.bin_at_with_mask(gx, gy + 1, false), // S
            self.bin_at_with_mask(gx - 1, gy, false), // W
        ]
    }

    pub fn neighbors_8(&self, bin_id: u32) -> [Option<u32>; 8] {
        let Ok((gx, gy)) = self.grid_coord_of_bin(bin_id) else {
            return [None, None, None, None, None, None, None, None];
        };
        let gx = gx as i32;
        let gy = gy as i32;

        [
            self.bin_at_with_mask(gx, gy - 1, false),     // N
            self.bin_at_with_mask(gx + 1, gy - 1, false), // NE
            self.bin_at_with_mask(gx + 1, gy, false),     // E
            self.bin_at_with_mask(gx + 1, gy + 1, false), // SE
            self.bin_at_with_mask(gx, gy + 1, false),     // S
            self.bin_at_with_mask(gx - 1, gy + 1, false), // SW
            self.bin_at_with_mask(gx - 1, gy, false),     // W
            self.bin_at_with_mask(gx - 1, gy - 1, false), // NW
        ]
    }
}
