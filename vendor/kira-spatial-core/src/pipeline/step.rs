use crate::field::FieldValue;
use crate::{CoreResult, CsrGraph, GridIndex, SpatialDomain, TilePlan};
use serde_json::Value;
use std::collections::BTreeMap;
use std::sync::Arc;

pub trait PipelineStep {
    fn name(&self) -> &'static str;
    fn run(&self, ctx: &mut PipelineContext) -> CoreResult<()>;
}

#[derive(Debug, Clone)]
#[non_exhaustive]
pub enum PipelineValue {
    Field(Arc<Vec<FieldValue>>),
    BufferF32(Arc<Vec<f32>>),
    Graph(Arc<CsrGraph>),
}

pub struct PipelineContext<'a> {
    pub domain: &'a SpatialDomain,
    pub grid: &'a GridIndex,
    pub tile_plan: &'a TilePlan,
    pub slots: BTreeMap<String, PipelineValue>,
    pub fields: BTreeMap<String, Vec<f32>>,
    pub metrics: BTreeMap<String, Value>,
}

impl<'a> PipelineContext<'a> {
    pub fn new(domain: &'a SpatialDomain, grid: &'a GridIndex, tile_plan: &'a TilePlan) -> Self {
        Self {
            domain,
            grid,
            tile_plan,
            slots: BTreeMap::new(),
            fields: BTreeMap::new(),
            metrics: BTreeMap::new(),
        }
    }

    pub fn insert_field(&mut self, name: impl Into<String>, values: Arc<Vec<FieldValue>>) {
        self.slots.insert(name.into(), PipelineValue::Field(values));
    }

    pub fn insert_graph(&mut self, name: impl Into<String>, graph: Arc<CsrGraph>) {
        self.slots.insert(name.into(), PipelineValue::Graph(graph));
    }

    pub fn insert_buffer_f32(&mut self, name: impl Into<String>, values: Arc<Vec<f32>>) {
        self.slots
            .insert(name.into(), PipelineValue::BufferF32(values));
    }

    pub fn get_field(&self, name: &str) -> Option<Arc<Vec<FieldValue>>> {
        match self.slots.get(name)? {
            PipelineValue::Field(v) => Some(Arc::clone(v)),
            _ => None,
        }
    }

    pub fn get_graph(&self, name: &str) -> Option<Arc<CsrGraph>> {
        match self.slots.get(name)? {
            PipelineValue::Graph(g) => Some(Arc::clone(g)),
            _ => None,
        }
    }

    pub fn get_buffer_f32(&self, name: &str) -> Option<Arc<Vec<f32>>> {
        match self.slots.get(name)? {
            PipelineValue::BufferF32(b) => Some(Arc::clone(b)),
            _ => None,
        }
    }
}
