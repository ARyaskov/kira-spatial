/// Optional barcode mapping row used for HD metadata enrichment.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct BarcodeMappingRow {
    /// Barcode string.
    pub barcode: String,
    /// Optional numeric cell identifier for callers that use numeric labels.
    pub cell_id: Option<u64>,
    /// Original cell label as stored in segmented Space Ranger output.
    pub cell_label: Option<String>,
    /// Parent 8 µm bin barcode.
    pub square_008um: Option<String>,
    /// Parent 16 µm bin barcode.
    pub square_016um: Option<String>,
    /// Whether the source bin lies within a segmented nucleus.
    pub in_nucleus: Option<bool>,
    /// Whether the source bin lies within a segmented cell.
    pub in_cell: Option<bool>,
    /// Optional grid row.
    pub grid_row: Option<u32>,
    /// Optional grid column.
    pub grid_col: Option<u32>,
    /// Optional x coordinate.
    pub x: Option<f32>,
    /// Optional y coordinate.
    pub y: Option<f32>,
}

/// Deterministically sorted barcode mapping table.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct BarcodeMappingTable {
    /// Mapping rows.
    pub rows: Vec<BarcodeMappingRow>,
}

impl BarcodeMappingTable {
    /// Creates a mapping table.
    pub fn new(rows: Vec<BarcodeMappingRow>) -> Self {
        Self { rows }
    }
}
