use crate::ga::chromosome::Chromosome;
use crate::ga::factory::{print_and_run, Algorithm};
use crate::ga::nsga_iii::{seed_worker_threads, with_worker_rng};
use rand::RngExt;
use rayon::prelude::*;
use std::fmt;
use std::io::{self, Write};

pub struct GeneticAlgorithm<T: Chromosome<T> + Clone> {
	chromosomes: Vec<T>,
	best_flags: Vec<bool>,
	best_chromosomes: Vec<usize>,
	current_best_size: usize,
	replace_by_generation: usize,
	prototype: T,
	number_of_crossover_points: usize,
	mutation_size: usize,
	crossover_probability: f32,
	mutation_probability: f32,
}

impl<T: Chromosome<T> + Clone> GeneticAlgorithm<T> {
	pub fn with_params(
		prototype: T,
		number_of_chromosomes: usize,
		replace_by_generation: usize,
		track_best: usize,
		number_of_crossover_points: usize,
		mutation_size: usize,
		crossover_probability: f32,
		mutation_probability: f32,
	) -> Self {
		let pop_size = number_of_chromosomes.max(2);
		let track_best = track_best.max(1).min(pop_size - 1);
		let mut ga = Self {
			chromosomes: Vec::with_capacity(pop_size),
			best_flags: vec![false; pop_size],
			best_chromosomes: vec![0; track_best],
			current_best_size: 0,
			replace_by_generation: 0,
			prototype,
			number_of_crossover_points,
			mutation_size,
			crossover_probability,
			mutation_probability,
		};
		ga.set_replace_by_generation(replace_by_generation);
		ga
	}

	pub fn new(
		prototype: T,
		number_of_crossover_points: usize,
		mutation_size: usize,
		crossover_probability: f32,
		mutation_probability: f32,
	) -> Self {
		Self::with_params(
			prototype,
			100,
			8,
			5,
			number_of_crossover_points,
			mutation_size,
			crossover_probability,
			mutation_probability,
		)
	}

	pub fn result(&self) -> &T {
		&self.chromosomes[self.best_chromosomes[0]]
	}

	pub fn set_replace_by_generation(&mut self, replace_by_generation: usize) {
		let limit = self.best_flags.len().saturating_sub(self.best_chromosomes.len());
		self.replace_by_generation = replace_by_generation.min(limit);
	}

	fn add_to_best(&mut self, chromosome_index: usize) {
		if (self.current_best_size == self.best_chromosomes.len()
			&& self.chromosomes[self.best_chromosomes[self.current_best_size - 1]].fitness()
				>= self.chromosomes[chromosome_index].fitness())
			|| self.best_flags[chromosome_index]
		{
			return;
		}

		let mut i = self.current_best_size;
		while i > 0 {
			if i < self.best_chromosomes.len() {
				if self.chromosomes[self.best_chromosomes[i - 1]].fitness()
					> self.chromosomes[chromosome_index].fitness()
				{
					break;
				}
				self.best_chromosomes[i] = self.best_chromosomes[i - 1];
			} else {
				self.best_flags[self.best_chromosomes[i - 1]] = false;
			}
			i -= 1;
		}

		self.best_chromosomes[i] = chromosome_index;
		self.best_flags[chromosome_index] = true;
		if self.current_best_size < self.best_chromosomes.len() {
			self.current_best_size += 1;
		}
	}

	fn is_in_best(&self, chromosome_index: usize) -> bool {
		self.best_flags[chromosome_index]
	}

	fn clear_best(&mut self) {
		self.best_flags.fill(false);
		self.current_best_size = 0;
	}
}

impl<T: Chromosome<T> + Clone + Send + Sync> GeneticAlgorithm<T> {
	fn initialize(&mut self) {
		let pop_size = self.best_flags.len();
		self.chromosomes = (0..pop_size)
			.into_par_iter()
			.map(|_| with_worker_rng(|rng| self.prototype.make_child_from_prototype(rng)))
			.collect();
		for i in 0..pop_size {
			self.add_to_best(i);
		}
	}

	fn replacement(&mut self) {
		let pop_len = self.chromosomes.len();
		let num_points = self.number_of_crossover_points;
		let crossover_prob = self.crossover_probability;
		let mutation_size = self.mutation_size;
		let mutation_prob = self.mutation_probability;

		// Parallel crossover
		let mut offspring: Vec<T> = (0..self.replace_by_generation)
			.into_par_iter()
			.map(|_| {
				with_worker_rng(|rng| {
					let p0 = &self.chromosomes[rng.random_range(0..pop_len)];
					let p1 = &self.chromosomes[rng.random_range(0..pop_len)];
					p0.crossover(p1, num_points, crossover_prob, rng)
				})
			})
			.collect();

		// Parallel mutation
		offspring.par_iter_mut().for_each(|child| {
			with_worker_rng(|rng| {
				child.mutation(mutation_size, mutation_prob, rng);
			});
		});

		for child in offspring {
			let ci = with_worker_rng(|rng| loop {
				let idx = rng.random_range(0..pop_len);
				if !self.is_in_best(idx) {
					break idx;
				}
			});
			self.chromosomes[ci] = child;
			self.add_to_best(ci);
		}
	}

	pub fn run(&mut self, max_repeat: usize, min_fitness: f32) {
		let criteria_len = self.prototype.objectives().len();
		let seed = (self.best_flags.len() as u64)
			.wrapping_mul(31)
			.wrapping_add(criteria_len as u64);
		seed_worker_threads(seed);

		self.clear_best();
		self.initialize();

		let mut current_generation = 0_usize;
		let mut best_not_enhance = 0_usize;
		let mut last_best_fit = 0.0_f32;

		loop {
			let best_fit = self.result().fitness();
			print!("\r\x1b[KFitness: {:>10.4} \t Generation: {}", best_fit, current_generation);
			let _ = io::stdout().flush();
			current_generation += 1;

			if best_fit > min_fitness {
				break;
			}

			if (best_fit - last_best_fit).abs() <= 1e-7_f32 {
				best_not_enhance += 1;
			} else {
				last_best_fit = best_fit;
				best_not_enhance = 0;
			}

			if best_not_enhance > (max_repeat / 100).max(1) {
				let rbg = self.replace_by_generation * 3;
				self.set_replace_by_generation(rbg);
				self.crossover_probability += 1.0;
			}

			self.replacement();
		}
	}
}

impl<T: Chromosome<T> + Clone> fmt::Display for GeneticAlgorithm<T> {
	fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
		write!(f, "Genetic Algorithm")
	}
}

impl<T: Chromosome<T> + Clone + Send + Sync> Algorithm<T> for GeneticAlgorithm<T> {
	fn run(&mut self, max_repeat: usize, min_fitness: f32) {
		let label = self.to_string();
		print_and_run(&label, max_repeat, min_fitness, |r, f| {
			GeneticAlgorithm::run(self, r, f)
		});
	}

	fn result_chromosome(&self) -> T {
		self.result().clone()
	}
}
