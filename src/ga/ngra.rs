use crate::ga::chromosome::Chromosome;
use crate::ga::factory::{print_and_run, Algorithm};
use crate::ga::nsga_ii::NsgaII;
use crate::ga::nsga_iii::{seed_worker_threads, with_worker_rng};
use rand::RngExt;
use rayon::prelude::*;
use std::cmp::Ordering;
use std::fmt;
use std::io::{self, Write};

pub struct Ngra<T: Chromosome<T> + Clone> {
	base: NsgaII<T>,
}

impl<T: Chromosome<T> + Clone> Ngra<T> {
	pub fn new(
		prototype: T,
		number_of_crossover_points: usize,
		mutation_size: usize,
		crossover_probability: f32,
		mutation_probability: f32,
	) -> Self {
		Self {
			base: NsgaII::new(
				prototype,
				number_of_crossover_points,
				mutation_size,
				crossover_probability,
				mutation_probability,
			),
		}
	}

	pub fn result(&self) -> Option<&T> {
		self.base.result()
	}
}

impl<T: Chromosome<T> + Clone + Send + Sync> Ngra<T> {
	pub fn crossing(&self, population: &[T]) -> Vec<T> {
		let pop_len = population.len();
		let mut sorted_indices: Vec<usize> = (0..pop_len).collect();
		sorted_indices.sort_by(|&a, &b| {
			population[b]
				.fitness()
				.partial_cmp(&population[a].fitness())
				.unwrap_or(Ordering::Equal)
		});

		let total_fitness = ((pop_len + 1) * pop_len / 2).max(1) as f64;
		let mut cum_prob = Vec::with_capacity(pop_len);
		let mut acc = 0.0_f64;
		for i in 0..pop_len {
			acc += i as f64 / total_fitness;
			cum_prob.push(acc);
		}

		let select_indices: Vec<f64> = with_worker_rng(|rng| {
			(0..pop_len)
				.map(|_| rng.random_range(0.0_f64..1.0_f64))
				.collect()
		});

		let mut pairs = Vec::with_capacity(pop_len / 2);
		let mut cur_pair = [0_usize; 2];
		for i in 0..pop_len {
			let mut selected_idx = sorted_indices[i];
			for j in 0..pop_len.saturating_sub(1) {
				if cum_prob[j] < select_indices[i] && cum_prob[j + 1] >= select_indices[i] {
					selected_idx = sorted_indices[j + 1];
					break;
				}
			}
			cur_pair[i % 2] = selected_idx;
			if i % 2 == 1 {
				pairs.push((cur_pair[0], cur_pair[1]));
			}
		}

		let num_points = self.base.number_of_crossover_points;
		let crossover_prob = self.base.crossover_probability;
		pairs
			.into_par_iter()
			.flat_map_iter(|(p0_idx, p1_idx)| {
				let p0 = &population[p0_idx];
				let p1 = &population[p1_idx];
				let (child0, child1) = with_worker_rng(|rng| {
					(
						p0.crossover(p1, num_points, crossover_prob, rng),
						p1.crossover(p0, num_points, crossover_prob, rng),
					)
				});
				std::iter::once(child0).chain(std::iter::once(child1))
			})
			.collect()
	}

	pub fn initialize(&self) -> Vec<T> {
		let pop = self.base.initialize();
		self.crossing(&pop)
	}

	pub fn run(&mut self, max_repeat: usize, min_fitness: f32) {
		let criteria_len = self.base.prototype.objectives().len();
		let seed = (self.base.population_size as u64)
			.wrapping_mul(31)
			.wrapping_add(criteria_len as u64);
		seed_worker_threads(seed);

		let mut population = self.initialize();
		let mut current_generation = 0_usize;
		let mut best_not_enhance = 0_usize;
		let mut last_best_fit = 0.0_f32;

		loop {
			if current_generation > 0 {
				let best_fit = self.result().map_or(0.0, |b| b.fitness());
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

				self.base.repeat_ratio = best_not_enhance as f32 * 100.0 / max_repeat.max(1) as f32;
				if best_not_enhance > (max_repeat / 100).max(1) {
					self.base.reform();
				}
			}

			// Parallel crossover
			let mut offspring = self.crossing(&population);

			// Parallel mutation
			let mutation_size = self.base.mutation_size;
			let mutation_prob = self.base.mutation_probability;
			offspring.par_iter_mut().for_each(|child| {
				with_worker_rng(|rng| {
					child.mutation(mutation_size, mutation_prob, rng);
				});
			});

			let mut total_chromosome = population;
			total_chromosome.extend(offspring);

			let fronts = self.base.non_dominated_sorting(&total_chromosome);
			population = self.base.replacement(&fronts, &total_chromosome);
			self.base.population_size = population.len();

			if current_generation == 0 {
				self.base.chromosomes = population.clone();
			} else {
				let mut combined = population.clone();
				combined.extend(self.base.chromosomes.iter().cloned());
				let new_best_front = self.base.non_dominated_sorting(&combined);
				self.base.chromosomes = self.base.replacement(&new_best_front, &combined);
			}
			current_generation += 1;
		}
	}
}

impl<T: Chromosome<T> + Clone> fmt::Display for Ngra<T> {
	fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
		write!(f, "Non-dominated Ranking Genetic Algorithm (NRGA)")
	}
}

impl<T: Chromosome<T> + Clone + Send + Sync> Algorithm<T> for Ngra<T> {
	fn run(&mut self, max_repeat: usize, min_fitness: f32) {
		let label = self.to_string();
		print_and_run(&label, max_repeat, min_fitness, |r, f| {
			Ngra::run(self, r, f)
		});
	}
	fn result_chromosome(&self) -> T {
		self.result()
			.cloned()
			.unwrap_or_else(|| self.base.prototype.make_new_from_prototype())
	}
}
