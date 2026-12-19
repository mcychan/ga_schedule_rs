use crate::ga::chromosome::Chromosome;
use crate::ga::factory::{print_and_run, Algorithm};
use crate::ga::nsga_iii::{seed_worker_threads, with_worker_rng};
use rand::seq::SliceRandom;
use rayon::prelude::*;
use std::cmp::Ordering;
use std::collections::HashMap;
use std::fmt;
use std::io::{self, Write};

pub struct NsgaII<T: Chromosome<T> + Clone> {
	pub chromosomes: Vec<T>,
	pub prototype: T,
	pub population_size: usize,
	pub number_of_crossover_points: usize,
	pub mutation_size: usize,
	pub crossover_probability: f32,
	pub mutation_probability: f32,
	pub repeat_ratio: f32,
}

impl<T: Chromosome<T> + Clone> NsgaII<T> {
	pub fn with_population_size(
		prototype: T,
		population_size: usize,
		number_of_crossover_points: usize,
		mutation_size: usize,
		crossover_probability: f32,
		mutation_probability: f32,
	) -> Self {
		Self {
			chromosomes: Vec::new(),
			prototype,
			population_size: population_size.max(2),
			number_of_crossover_points,
			mutation_size,
			crossover_probability,
			mutation_probability,
			repeat_ratio: 0.0,
		}
	}

	pub fn new(
		prototype: T,
		number_of_crossover_points: usize,
		mutation_size: usize,
		crossover_probability: f32,
		mutation_probability: f32,
	) -> Self {
		Self::with_population_size(
			prototype,
			100,
			number_of_crossover_points,
			mutation_size,
			crossover_probability,
			mutation_probability,
		)
	}

	pub fn result(&self) -> Option<&T> {
		self.chromosomes.first()
	}

	pub fn non_dominated_sorting(&self, population: &[T]) -> Vec<Vec<usize>> {
		let len = population.len();
		let mut s = vec![Vec::new(); len];
		let mut n = vec![0_usize; len];
		let mut fronts = vec![Vec::new()];

		for p in 0..len {
			for q in 0..len {
				if p == q {
					continue;
				}
				if population[p].dominates(&population[q]) {
					s[p].push(q);
				} else if population[q].dominates(&population[p]) {
					n[p] += 1;
				}
			}
			if n[p] == 0 {
				fronts[0].push(p);
			}
		}

		let mut i = 0;
		while !fronts[i].is_empty() {
			let mut next_front = Vec::new();
			for &p in &fronts[i] {
				for &q in &s[p] {
					n[q] -= 1;
					if n[q] == 0 {
						next_front.push(q);
					}
				}
			}
			i += 1;
			fronts.push(next_front);
		}

		fronts.pop();
		fronts
	}
}

impl<T: Chromosome<T> + Clone> NsgaII<T> {
	fn calculate_crowding_distance(front: &[usize], total: &[T]) -> HashMap<usize, f32> {
		let mut distance = HashMap::new();
		let mut obj: Vec<(usize, f32)> = Vec::new();

		for &key in front {
			distance.insert(key, 0.0_f32);
			let fitness = total[key].fitness();
			if !obj.iter().any(|&(_, f)| (f - fitness).abs() <= f32::EPSILON) {
				obj.push((key, fitness));
			}
		}

		if obj.is_empty() {
			return distance;
		}

		obj.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(Ordering::Equal));
		let last = obj.len() - 1;
		distance.insert(obj[last].0, f32::MAX);
		distance.insert(obj[0].0, f32::MAX);

		if obj.len() > 1 {
			let diff2 = total[obj[last].0].difference(&total[obj[0].0]) as f32;
			if diff2 > 0.0 {
				for i in 1..last {
					let diff = total[obj[i + 1].0].difference(&total[obj[i - 1].0]) as f32 / diff2;
					if let Some(d) = distance.get_mut(&obj[i].0) {
						*d += diff;
					}
				}
			}
		}

		distance
	}

	pub fn replacement(&self, fronts: &[Vec<usize>], total: &[T]) -> Vec<T> {
		let mut new_pop = Vec::with_capacity(self.population_size);
		let mut count = 0_usize;

		'outer: while count < self.population_size {
			if fronts.is_empty() {
				break;
			}
			for row in fronts {
				count += row.len();
				if count > self.population_size {
					let distance = Self::calculate_crowding_distance(row, total);
					let mut sorted: Vec<(usize, f32)> = distance.into_iter().collect();
					sorted.sort_by(|a, b| {
						b.1.partial_cmp(&a.1)
							.unwrap_or(Ordering::Equal)
							.then_with(|| b.0.cmp(&a.0))
					});
					for (j, _) in sorted {
						if new_pop.len() >= self.population_size {
							break 'outer;
						}
						new_pop.push(j);
					}
					break 'outer;
				}
				new_pop.extend_from_slice(row);
			}
		}

		new_pop.into_iter().map(|idx| total[idx].clone()).collect()
	}

	pub fn reform(&mut self) {
		if self.crossover_probability < 95.0 {
			self.crossover_probability += 1.0;
		} else if self.mutation_probability < 30.0 {
			self.mutation_probability += 1.0;
		}
	}
}

impl<T: Chromosome<T> + Clone + Send + Sync> NsgaII<T> {
	pub fn initialize(&self) -> Vec<T> {
		(0..self.population_size)
			.into_par_iter()
			.map(|_| with_worker_rng(|rng| self.prototype.make_child_from_prototype(rng)))
			.collect()
	}

	pub fn crossing(&self, population: &[T]) -> Vec<T> {
		let pop_size = population.len();
		let mut indices: Vec<usize> = (0..pop_size).collect();
		with_worker_rng(|rng| indices.shuffle(rng));

		let half = pop_size / 2;
		let num_points = self.number_of_crossover_points;
		let crossover_prob = self.crossover_probability;

		(0..half)
			.into_par_iter()
			.flat_map_iter(|m| {
				let p0 = &population[indices[2 * m]];
				let p1 = &population[indices[2 * m + 1]];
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

	pub fn run(&mut self, max_repeat: usize, min_fitness: f32) {
		let criteria_len = self.prototype.objectives().len();
		let seed = (self.population_size as u64)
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

				self.repeat_ratio = best_not_enhance as f32 * 100.0 / max_repeat.max(1) as f32;
				if best_not_enhance > (max_repeat / 100).max(1) {
					self.reform();
				}
			}

			// Parallel crossover
			let mut offspring = self.crossing(&population);

			// Parallel mutation
			let mutation_size = self.mutation_size;
			let mutation_prob = self.mutation_probability;
			offspring.par_iter_mut().for_each(|child| {
				with_worker_rng(|rng| {
					child.mutation(mutation_size, mutation_prob, rng);
				});
			});

			let mut total_chromosome = population;
			total_chromosome.extend(offspring);

			let fronts = self.non_dominated_sorting(&total_chromosome);
			population = self.replacement(&fronts, &total_chromosome);
			self.population_size = population.len();

			if current_generation == 0 {
				self.chromosomes = population.clone();
			} else {
				let mut combined = population.clone();
				combined.extend(self.chromosomes.iter().cloned());
				let new_best_front = self.non_dominated_sorting(&combined);
				self.chromosomes = self.replacement(&new_best_front, &combined);
			}
			current_generation += 1;
		}
	}
}

impl<T: Chromosome<T> + Clone> fmt::Display for NsgaII<T> {
	fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
		write!(f, "NSGA II")
	}
}

impl<T: Chromosome<T> + Clone + Send + Sync> Algorithm<T> for NsgaII<T> {
	fn run(&mut self, max_repeat: usize, min_fitness: f32) {
		let label = self.to_string();
		print_and_run(&label, max_repeat, min_fitness, |r, f| {
			NsgaII::run(self, r, f)
		});
	}
	fn result_chromosome(&self) -> T {
		self.result()
			.cloned()
			.unwrap_or_else(|| self.prototype.make_new_from_prototype())
	}
}
