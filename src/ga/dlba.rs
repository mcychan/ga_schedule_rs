use crate::ga::chromosome::Chromosome;
use crate::ga::factory::{print_and_run, Algorithm};
use crate::ga::levy_flights::LevyFlights;
use crate::ga::nsga_iii::{seed_worker_threads, with_worker_rng, NsgaIII};
use rand::RngExt;
use rayon::prelude::*;
use std::fmt;
use std::io::{self, Write};

pub struct Dlba<T: Chromosome<T> + Clone> {
	base: NsgaIII<T>,
	current_generation: usize,
	max_iterations: usize,
	chromlen: usize,
	min_value: i32,
	alpha: f64,
	pa: f64,
	loudness: Vec<f64>,
	rate: Vec<f64>,
	g_best: Option<Vec<f32>>,
	position: Vec<Vec<f32>>,
	max_values: Vec<i32>,
	lf: Option<LevyFlights>,
}

impl<T: Chromosome<T> + Clone> Dlba<T> {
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
			current_generation: 0,
			max_iterations: 5000,
			chromlen: 0,
			min_value: 0,
			alpha: 0.9,
			pa: 0.25,
			loudness: Vec::new(),
			rate: Vec::new(),
			g_best: None,
			position: Vec::new(),
			max_values: Vec::new(),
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

	fn update_positions(&mut self, population: &mut [T]) {
		let pop_size = self.base.population_size();
		let mut mean = if self.loudness.is_empty() {
			0.0
		} else {
			self.loudness.iter().sum::<f64>() / self.loudness.len() as f64
		};

		if self.g_best.is_none() {
			self.g_best = Some(self.position[0].clone());
		}
		let mut prev_best = self.base.prototype.make_empty_from_prototype(None);
		prev_best.update_positions(self.g_best.as_mut().unwrap());

		let lf = self.lf.as_ref().expect("LevyFlights initialized");
		let cur_gen = self.current_generation as f32;

		with_worker_rng(|rng| {
			for i in 0..pop_size {
				let beta = rng.random_range(0.0_f64..1.0_f64) as f32;
				let rand_val = rng.random_range(0.0_f64..1.0_f64);
				let mut beta1 = rng.random_range(-1.0_f64..1.0_f64) as f32;
				if beta1.abs() < 1e-6 {
					beta1 = 1e-6;
				}
				let mut beta2 = rng.random_range(-1.0_f64..1.0_f64) as f32;
				if beta2.abs() < 1e-6 {
					beta2 = 1e-6;
				}

				let r1 = rng.random_range(0..pop_size);
				let mut r2 = rng.random_range(0..pop_size);
				while pop_size > 1 && r1 == r2 {
					r2 = rng.random_range(0..pop_size);
				}
				let r3 = rng.random_range(0..pop_size);
				let mut r4 = rng.random_range(0..pop_size);
				while pop_size > 1 && r3 == r4 {
					r4 = rng.random_range(0..pop_size);
				}
				let _ = r4;

				let gb = self.g_best.as_ref().unwrap();
				let dim = self.position[i].len();
				for j in 0..dim {
					let max_v = self.max_values[j] as f32;
					let min_v = self.min_value as f32;
					let f1 = ((min_v - max_v) * cur_gen / beta1 + max_v) * beta;
					let f2 = ((max_v - min_v) * cur_gen / beta2 + min_v) * beta;
					let p_r1 = self.position[r1][j];
					let p_r2 = self.position[r2][j];
					self.position[i][j] = gb[j] + f1 * (p_r1 - p_r2) + f2 * 0.0;

					if rand_val > self.rate[i] {
						let eps = rng.random_range(-1.0_f64..1.0_f64);
						self.position[i][j] += (gb[j] as f64 + eps * mean) as f32;
					}
				}

				let g_best = self.g_best.take();
				self.g_best = Some(lf.update_position(
					&mut population[i],
					&mut self.position,
					i,
					g_best,
					rng,
				));
			}
		});

		let mut global_best = self.base.prototype.make_empty_from_prototype(None);
		global_best.update_positions(self.g_best.as_mut().unwrap());
		mean = if self.rate.is_empty() {
			0.0
		} else {
			self.rate.iter().sum::<f64>() / self.rate.len() as f64
		};

		with_worker_rng(|rng| {
			for i in 0..pop_size {
				let rand_val = rng.random_range(0.0_f64..1.0_f64);
				if rand_val < self.loudness[i] {
					let mut eta = rng.random_range(-1.0_f64..1.0_f64);
					if eta.abs() < 1e-6 {
						eta = 1e-6;
					}
					let gb = self.g_best.as_ref().unwrap();
					let dim = self.position[i].len();
					for j in 0..dim {
						self.position[i][j] = (gb[j] as f64 + eta * mean) as f32;
					}
					if prev_best.dominates(&global_best) {
						self.rate[i] *= (self.current_generation as f64 / eta).powi(3);
						self.loudness[i] *= self.alpha;
					}
				}
				self.position[i] = lf.optimum(&mut self.position[i], &mut population[i]);
			}
		});
	}
}

impl<T: Chromosome<T> + Clone + Send + Sync> Dlba<T> {
	fn initialize(&mut self) -> Vec<T> {
		self.max_values.clear();
		self.base
			.prototype
			.make_empty_from_prototype(Some(&mut self.max_values));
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
					self.rate = vec![0.0; pop_size];
					self.loudness = vec![0.0; pop_size];
					self.position = vec![vec![0.0_f32; self.chromlen]; pop_size];
					self.lf = Some(LevyFlights::new(self.chromlen));
				}
				self.rate[i] = rng.random_range(0.0_f64..1.0_f64);
				self.loudness[i] = rng.random_range(0.0_f64..1.0_f64) + 1.0;
			}
		});
		pop
	}

	fn replacement(&mut self, population: &mut Vec<T>) -> Vec<T> {
		self.update_positions(population);
		let pop_size = self.base.population_size();
		for i in 0..pop_size {
			let mut chromosome = self.base.prototype.make_empty_from_prototype(None);
			chromosome.update_positions(&mut self.position[i]);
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

		self.current_generation = 0;
		let mut best_not_enhance = 0_usize;
		let mut last_best_fit = 0.0_f32;
		let mut cur = 0_usize;
		let mut next = 1_usize;

		while self.current_generation < self.max_iterations {
			if self.current_generation > 0 {
				let best_fit = self.result().fitness();
				print!(
					"\r\x1b[KFitness: {:>10.4} \t Generation: {}",
					best_fit, self.current_generation
				);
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
			self.current_generation += 1;
		}
	}
}

impl<T: Chromosome<T> + Clone> fmt::Display for Dlba<T> {
	fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
		write!(
			f,
			"Bat algorithm with differential operator and Levy flights trajectory (DLBA)"
		)
	}
}

impl<T: Chromosome<T> + Clone + Send + Sync> Algorithm<T> for Dlba<T> {
	fn run(&mut self, max_repeat: usize, min_fitness: f32) {
		let label = self.to_string();
		print_and_run(&label, max_repeat, min_fitness, |r, f| {
			Dlba::run(self, r, f)
		});
	}
	fn result_chromosome(&self) -> T {
		self.result()
	}
}
