use crate::ga::amga2::Amga2;
use crate::ga::ap_nsga_iii::ApNsgaIII;
use crate::ga::chromosome::Chromosome;
use crate::ga::cso::Cso;
use crate::ga::dlba::Dlba;
use crate::ga::fpa::Fpa;
use crate::ga::ga_qpso::GaQpso;
use crate::ga::genetic_algorithm::GeneticAlgorithm;
use crate::ga::ngra::Ngra;
use crate::ga::nsga_ii::NsgaII;
use crate::ga::nsga_iii::NsgaIII;

pub trait Algorithm<T: Chromosome<T> + Clone>: std::fmt::Display {
	fn run(&mut self, max_repeat: usize, min_fitness: f32);
	fn result_chromosome(&self) -> T;
}

pub(crate) fn print_and_run<F>(label: &str, max_repeat: usize, min_fitness: f32, run_fn: F)
where
	F: FnOnce(usize, f32),
{
	println!(
		"GaSchedule Version {} . Making a Class Schedule Using {}.",
		env!("CARGO_PKG_VERSION"),
		label
	);
	println!("Copyright (C) 2022 - 2024 Miller Cy Chan.");
	run_fn(max_repeat, min_fitness);
}

pub fn create_algorithm<T>(alg_name: &str, prototype: &T) -> Box<dyn Algorithm<T>>
where
	T: Chromosome<T> + Clone + Send + Sync + 'static,
{
	let seed = prototype.make_new_from_prototype();
	match alg_name {
		"ga" => Box::new(GeneticAlgorithm::new(seed, 2, 2, 80.0, 3.0)),
		"nsga2" => Box::new(NsgaII::new(seed, 2, 2, 80.0, 3.0)),
		"ngra" => Box::new(Ngra::new(seed, 2, 2, 80.0, 3.0)),
		"nsga3" => Box::new(NsgaIII::new(seed, 2, 2, 80.0, 3.0)),
		"ap_nsga3" => Box::new(ApNsgaIII::new(seed, 2, 2, 80.0, 3.0)),
		"amga2" => Box::new(Amga2::new(seed, 0.35, 2, 80.0, 3.0)),
		"dlba" => Box::new(Dlba::new(seed, 2, 2, 80.0, 3.0)),
		"fpa" => Box::new(Fpa::new(seed, 2, 2, 80.0, 3.0)),
		"ga_qpso" => Box::new(GaQpso::new(seed, 2, 2, 80.0, 3.0)),
		_ => Box::new(Cso::new(seed, 2, 2, 80.0, 3.0)),
	}
}
