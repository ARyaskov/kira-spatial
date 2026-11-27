use crate::field::{PanelFieldConfig, PanelReduce};
use std::collections::HashMap;
use std::sync::Arc;

const DEFAULT_CAP_BYTES: usize = 512 * 1024 * 1024;
const FNV64_OFFSET: u64 = 0xcbf29ce484222325;
const FNV64_PRIME: u64 = 0x0000_0100_0000_01B3;

#[derive(Debug, Clone)]
pub struct CacheEntry {
    pub last_used: u64,
    pub bytes: usize,
    pub data: Arc<Vec<f32>>,
}

#[derive(Debug)]
pub struct FieldCache {
    cap_bytes: usize,
    clock: u64,
    current_bytes: usize,
    genes: HashMap<u32, CacheEntry>,
    panels: HashMap<u64, CacheEntry>,
}

impl Default for FieldCache {
    fn default() -> Self {
        Self::new(DEFAULT_CAP_BYTES)
    }
}

impl FieldCache {
    pub fn new(cap_bytes: usize) -> Self {
        Self {
            cap_bytes: if cap_bytes == 0 {
                DEFAULT_CAP_BYTES
            } else {
                cap_bytes
            },
            clock: 0,
            current_bytes: 0,
            genes: HashMap::new(),
            panels: HashMap::new(),
        }
    }

    pub fn default_cap() -> usize {
        DEFAULT_CAP_BYTES
    }

    pub fn get_gene(&mut self, gene_id: u32) -> Option<Arc<Vec<f32>>> {
        self.clock = self.clock.wrapping_add(1);
        let entry = self.genes.get_mut(&gene_id)?;
        entry.last_used = self.clock;
        Some(Arc::clone(&entry.data))
    }

    pub fn put_gene(&mut self, gene_id: u32, data: Arc<Vec<f32>>) {
        self.clock = self.clock.wrapping_add(1);
        self.insert_gene(gene_id, data);
        self.evict_to_cap();
    }

    pub fn get_panel(&mut self, key: u64) -> Option<Arc<Vec<f32>>> {
        self.clock = self.clock.wrapping_add(1);
        let entry = self.panels.get_mut(&key)?;
        entry.last_used = self.clock;
        Some(Arc::clone(&entry.data))
    }

    pub fn put_panel(&mut self, key: u64, data: Arc<Vec<f32>>) {
        self.clock = self.clock.wrapping_add(1);
        self.insert_panel(key, data);
        self.evict_to_cap();
    }

    fn insert_gene(&mut self, gene_id: u32, data: Arc<Vec<f32>>) {
        let bytes = data.len().saturating_mul(std::mem::size_of::<f32>());
        if let Some(prev) = self.genes.remove(&gene_id) {
            self.current_bytes = self.current_bytes.saturating_sub(prev.bytes);
        }
        self.current_bytes = self.current_bytes.saturating_add(bytes);
        self.genes.insert(
            gene_id,
            CacheEntry {
                last_used: self.clock,
                bytes,
                data,
            },
        );
    }

    fn insert_panel(&mut self, key: u64, data: Arc<Vec<f32>>) {
        let bytes = data.len().saturating_mul(std::mem::size_of::<f32>());
        if let Some(prev) = self.panels.remove(&key) {
            self.current_bytes = self.current_bytes.saturating_sub(prev.bytes);
        }
        self.current_bytes = self.current_bytes.saturating_add(bytes);
        self.panels.insert(
            key,
            CacheEntry {
                last_used: self.clock,
                bytes,
                data,
            },
        );
    }

    fn evict_to_cap(&mut self) {
        while self.current_bytes > self.cap_bytes {
            if !self.evict_one() {
                break;
            }
        }
    }

    fn evict_one(&mut self) -> bool {
        let oldest_gene = self
            .genes
            .iter()
            .map(|(&k, v)| (v.last_used, 0_u8, k as u64))
            .min();
        let oldest_panel = self
            .panels
            .iter()
            .map(|(&k, v)| (v.last_used, 1_u8, k))
            .min();

        let victim = match (oldest_gene, oldest_panel) {
            (None, None) => return false,
            (Some(g), None) => g,
            (None, Some(p)) => p,
            (Some(g), Some(p)) => g.min(p),
        };

        if victim.1 == 0 {
            if let Some(entry) = self.genes.remove(&(victim.2 as u32)) {
                self.current_bytes = self.current_bytes.saturating_sub(entry.bytes);
                return true;
            }
            return false;
        }

        if let Some(entry) = self.panels.remove(&victim.2) {
            self.current_bytes = self.current_bytes.saturating_sub(entry.bytes);
            return true;
        }
        false
    }
}

pub fn hash_panel_key(cfg: &PanelFieldConfig) -> u64 {
    let mut h = FNV64_OFFSET;

    hash_u8(&mut h, reduce_tag(cfg.reduce));
    if let PanelReduce::TrimmedMean { trim_frac } = cfg.reduce {
        hash_u32(&mut h, trim_frac.to_bits());
    }

    let mut pairs: Vec<(u32, u32)> = match &cfg.gene_weights {
        Some(w) => cfg
            .genes
            .iter()
            .copied()
            .zip(w.iter().map(|x| x.to_bits()))
            .collect(),
        None => cfg.genes.iter().copied().map(|g| (g, 0)).collect(),
    };
    pairs.sort_unstable();

    for (g, w) in pairs {
        hash_u32(&mut h, g);
        hash_u32(&mut h, w);
    }

    h
}

fn reduce_tag(r: PanelReduce) -> u8 {
    match r {
        PanelReduce::Sum => 1,
        PanelReduce::Mean => 2,
        PanelReduce::TrimmedMean { .. } => 3,
        PanelReduce::WeightedMean => 4,
    }
}

fn hash_u8(h: &mut u64, x: u8) {
    *h ^= x as u64;
    *h = h.wrapping_mul(FNV64_PRIME);
}

fn hash_u32(h: &mut u64, x: u32) {
    for b in x.to_le_bytes() {
        hash_u8(h, b);
    }
}
