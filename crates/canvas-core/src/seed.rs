#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Seed(pub u64);

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SeedMode {
    #[default]
    Random,
    Fixed(Seed),
}

/// Produces a seed for a job using the selected mode.
pub fn resolve_seed(mode: SeedMode) -> Seed {
    match mode {
        SeedMode::Random => todo!("random seed source"),
        SeedMode::Fixed(seed) => seed,
    }
}
