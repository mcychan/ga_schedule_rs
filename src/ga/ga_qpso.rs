use crate::ga::chromosome::Chromosome;
use crate::ga::factory::{print_and_run, Algorithm};
use crate::ga::levy_flights::sample_gaussian;
use crate::ga::nsga_iii::{seed_worker_threads, with_worker_rng, NsgaIII};
use rand::{rngs::StdRng, RngExt};
use rayon::prelude::*;
use std::fmt;
use std::io::{self, Write};

const ALPHA0: f64 = 0.5;
const ALPHA1: f64 = 0.96;

pub struct GaQpso<T: Chromosome<T> + Clone> {
	base: NsgaIII<T>,
	current_generation: usize,
	max_iterations: usize,
	chromlen: usize,
	g_best: Vec<f32>,
	p_best_score: Vec<f32>,
	p_best_position: Vec<Vec<f32>>,
	current_position: Vec<Vec<f32>>,
}

impl<T: Chromosome<T> + Clone> GaQpso<T> {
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
			g_best: Vec::new(),
			p_best_score: Vec::new(),
			p_best_position: Vec::new(),
			current_position: Vec::new(),
		}
	}

	pub fn result(&self) -> T {
		self.base.result()
	}

	fn optimum(&self, local_val: &mut [f32], chromosome: &mut T) -> Vec<f32> {
		let mut local_best = self.base.prototype.make_empty_from_prototype(None);
		local_best.update_positions(local_val);

		if local_best.dominates(chromosome) {
			chromosome.update_positions(local_val);
			return local_val.to_vec();
		}

		let mut positions = vec![0.0_f32; self.chromlen];
		chromosome.extract_positions(&mut positions);
		positions
	}

	fn gaussian(x: f64, sigma: f32, rng: &mut StdRng) -> f64 {
		sample_gaussian(rng) * sigma as f64 + x
	}

	fn update_position(&mut self, population: &mut [T]) {
		let pop_size = self.base.population_size();
		let mut m_best = vec![0.0_f32; self.chromlen];
		let snapshot = self.current_position.clone();

		for i in 0..pop_size {
			let fitness = population[i].fitness();
			if fitness > self.p_best_score[i] {
				self.p_best_score[i] = fitness;
				population[i].extract_positions(&mut self.current_position[i]);
				self.p_best_position[i] = self.current_position[i].clone();
			}
			let mut g_best = self.g_best.clone();
			self.g_best = self.optimum(&mut g_best, &mut population[i]);

			for j in 0..self.chromlen {
				m_best[j] += self.p_best_position[i][j] / pop_size as f32;
			}
		}

		let alpha = ALPHA0
			+ (self.max_iterations - self.current_generation) as f64 * (ALPHA1 - ALPHA0)
				/ self.max_iterations as f64;
		let mut_prob = self.base.mutation_probability();

		with_worker_rng(|rng| {
			for i in 0..pop_size {
				for j in 0..self.chromlen {
					let phi = rng.random_range(0.0_f64..1.0_f64);
					let u = rng.random_range(f64::MIN_POSITIVE..1.0_f64);
					let p = phi * self.p_best_position[i][j] as f64
						+ (1.0 - phi) * self.g_best[j] as f64;
					let np_gauss = Self::gaussian(p, m_best[j] - self.p_best_position[i][j], rng);
					let np = if (rng.random_range(0..100) as f32) < mut_prob {
						p
					} else {
						np_gauss
					};

					let term = alpha * (m_best[j] - snapshot[i][j]).abs() as f64 * (1.0 / u).ln();
					if rng.random_range(0.0_f64..1.0_f64) > 0.5 {
						self.current_position[i][j] += (np + term) as f32;
					} else {
						self.current_position[i][j] += (np - term) as f32;
					}
				}
				let mut cur_pos = self.current_position[i].clone();
				self.current_position[i] = self.optimum(&mut cur_pos, &mut population[i]);
			}
		});
	}
}

impl<T: Chromosome<T> + Clone + Send + Sync> GaQpso<T> {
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
					self.g_best = vec![0.0; self.chromlen];
					self.p_best_score = vec![0.0; pop_size];
					self.p_best_position = vec![vec![0.0; self.chromlen]; pop_size];
					self.current_position = vec![vec![0.0; self.chromlen]; pop_size];
				}
			}
		});
		pop
	}

	fn replacement(&mut self, population: &mut Vec<T>) -> Vec<T> {
		self.update_position(population);
		let pop_size = self.base.population_size();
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

		self.current_generation = 0;
		let mut best_not_enhance = 0_usize;
		let mut last_best_fit = 0.0_f32;
		let mut cur = 0_usize;
		let mut next = 1_usize;

		while self.current_generation < self.max_iterations {
			if self.current_generation > 0 {
				let best_fit = self.result().fitness();
				print!(
					"\r\x1b[KFitness: {:>10.4} \t Generation: {}    ",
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
					self.base.reform();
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

impl<T: Chromosome<T> + Clone> fmt::Display for GaQpso<T> {
	fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
		write!(f, "Gaussian distributed local attractor QPSO (GAQPSO)")
	}
}

impl<T: Chromosome<T> + Clone + Send + Sync> Algorithm<T> for GaQpso<T> {
	fn run(&mut self, max_repeat: usize, min_fitness: f32) {
		let label = self.to_string();
		print_and_run(&label, max_repeat, min_fitness, |r, f| {
			GaQpso::run(self, r, f)
		});
	}
	fn result_chromosome(&self) -> T {
		self.result()
	}
}
