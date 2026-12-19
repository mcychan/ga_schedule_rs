use crate::ga::chromosome::Chromosome;
use crate::ga::factory::{print_and_run, Algorithm};
use crate::ga::levy_flights::LevyFlights;
use crate::ga::nsga_iii::{seed_worker_threads, with_worker_rng, NsgaIII};
use rand::RngExt;
use rayon::prelude::*;
use std::fmt;
use std::io::{self, Write};

pub struct Cso<T: Chromosome<T> + Clone> {
	base: NsgaIII<T>,
	max_iterations: usize,
	chromlen: usize,
	pa: f64,
	g_best: Option<Vec<f32>>,
	current_position: Vec<Vec<f32>>,
	lf: Option<LevyFlights>,
}

impl<T: Chromosome<T> + Clone> Cso<T> {
	pub fn new(
		prototype: T,
		number_of_crossover_points: usize,
		mutation_size: usize,
		crossover_probability: f32,
		mutation_probability: f32,
	) -> Self {
		let mut base = NsgaIII::new(
			prototype,
			number_of_crossover_points,
			mutation_size,
			crossover_probability,
			mutation_probability,
		);
		base.set_population_size(100);
		Self {
			base,
			max_iterations: 5000,
			chromlen: 0,
			pa: 0.25,
			g_best: None,
			current_position: Vec::new(),
			lf: None,
		}
	}

	pub fn result(&self) -> T {
		self.base.result()
	}

	fn reform(&mut self) {
		if self.base.crossover_probability < 95.0 {
			self.base.crossover_probability += 1.0;
		} else if self.pa < 0.5 {
			self.pa += 0.01;
		}
	}

	fn update_velocities(&mut self, population: &mut [T]) {
		let pop_size = self.base.population_size();
		let snapshot = self.current_position.clone();
		let lf = self.lf.as_ref().expect("LevyFlights initialized");
		let pa = self.pa;
		let bound = pop_size.min(5);

		with_worker_rng(|rng| {
			for i in 0..pop_size {
				let mut changed = false;
				for j in 0..self.chromlen {
					if rng.random_range(0.0_f64..1.0_f64) < pa {
						changed = true;
						let d1 = rng.random_range(0..bound);
						let mut d2 = rng.random_range(0..bound);
						while bound > 1 && d1 == d2 {
							d2 = rng.random_range(0..bound);
						}
						let delta = rng.random_range(0.0_f64..1.0_f64)
							* (snapshot[d1][j] - snapshot[d2][j]) as f64;
						self.current_position[i][j] += delta as f32;
					}
				}
				if changed {
					self.current_position[i] =
						lf.optimum(&mut self.current_position[i], &mut population[i]);
				}
			}
		});
	}
}

impl<T: Chromosome<T> + Clone + Send + Sync> Cso<T> {
	fn initialize(&mut self) -> Vec<T> {
		let pop_size = self.base.population_size();
		let mut pop = Vec::with_capacity(pop_size);
		with_worker_rng(|rng| {
			for i in 0..pop_size {
				let mut positions = Vec::new();
				pop.push(
					self.base
						.prototype
						.make_new_from_prototype_with_positions(&mut positions, rng),
				);
				if i == 0 {
					self.chromlen = positions.len();
					self.current_position = vec![vec![0.0_f32; self.chromlen]; pop_size];
					self.lf = Some(LevyFlights::new(self.chromlen));
				}
			}
		});
		pop
	}

	fn replacement(&mut self, population: &mut Vec<T>) -> Vec<T> {
		let pop_size = self.base.population_size();
		{
			let lf = self.lf.as_ref().expect("LevyFlights initialized");
			let g_best = self.g_best.take();
			self.g_best = with_worker_rng(|rng| {
				lf.update_positions(population, pop_size, &mut self.current_position, g_best, rng)
			});
		}
		self.update_velocities(population);

		for i in 0..pop_size {
			let mut chromosome = self.base.prototype.make_empty_from_prototype(None);
			chromosome.update_positions(&mut self.current_position[i]);
			population[i] = chromosome;
		}

		self.base.replacement(population)
	}

	pub fn run(&mut self, max_repeat: usize, min_fitness: f32) {
		let criteria_len = self.base.result().objectives().len();
		let seed = (self.base.population_size() as u64)
			.wrapping_mul(31)
			.wrapping_add(criteria_len as u64);
		seed_worker_threads(seed);

		let mut pop = [self.initialize(), Vec::new()];
		self.base.update_best_from_candidates(pop[0].iter());

		let mut current_generation = 0_usize;
		let mut best_not_enhance = 0_usize;
		let mut last_best_fit = 0.0_f32;
		let mut cur = 0_usize;
		let mut next = 1_usize;

		while current_generation < self.max_iterations {
			if current_generation > 0 {
				let best_fit = self.result().fitness();
				print!("\r\x1b[KFitness: {:>10.4} \t Generation: {}", best_fit, current_generation);
				let _ = io::stdout().flush();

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
					self.reform();
				}
			}

			// Parallel crossover
			let mut offspring = self.base.crossing(&pop[cur]);

			// Parallel mutation
			let mutation_size = self.base.mutation_size();
			let mutation_prob = self.base.mutation_probability();
			offspring.par_iter_mut().for_each(|child| {
				with_worker_rng(|rng| {
					child.mutation(mutation_size, mutation_prob, rng);
				});
			});

			pop[cur].extend(offspring);
			pop[next] = self.replacement(&mut pop[cur]);
			self.base
				.update_best_from_candidates(pop[next].iter().chain(pop[cur].iter()));

			std::mem::swap(&mut cur, &mut next);
			current_generation += 1;
		}
	}
}

impl<T: Chromosome<T> + Clone> fmt::Display for Cso<T> {
	fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
		write!(f, "Cuckoo Search Optimization (CSO)")
	}
}

impl<T: Chromosome<T> + Clone + Send + Sync> Algorithm<T> for Cso<T> {
	fn run(&mut self, max_repeat: usize, min_fitness: f32) {
		let label = self.to_string();
		print_and_run(&label, max_repeat, min_fitness, |r, f| {
			Cso::run(self, r, f)
		});
	}
	fn result_chromosome(&self) -> T {
		self.result()
	}
}
