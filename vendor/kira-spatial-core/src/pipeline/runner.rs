use crate::CoreResult;
use crate::pipeline::{PipelineContext, PipelineStep};

#[derive(Default)]
pub struct Pipeline {
    pub steps: Vec<Box<dyn PipelineStep>>,
}

impl Pipeline {
    pub fn new(steps: Vec<Box<dyn PipelineStep>>) -> Self {
        Self { steps }
    }

    pub fn run_all(&self, ctx: &mut PipelineContext) -> CoreResult<()> {
        for step in &self.steps {
            step.run(ctx)?;
        }
        Ok(())
    }
}
