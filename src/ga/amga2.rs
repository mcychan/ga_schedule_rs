use crate::ga::chromosome::Chromosome;
use crate::ga::factory::{print_and_run, Algorithm};
use crate::ga::nsga_iii::{seed_worker_threads, with_worker_rng};
use rand::RngExt;
use rayon::prelude::*;
use std::cmp::Ordering;
use std::collections::{HashSet, VecDeque};
use std::fmt;
use std::io::{self, Write};

#[derive(Clone, Copy, Debug)]
struct DistanceMatrix {
	index1: usize,
	index2: usize,
	distance: f32,
}

impl PartialEq for DistanceMatrix {
	fn eq(&self, other: &Self) -> bool {
		self.distance == other.distance
			&& self.index1 == other.index1
			&& self.index2 == other.index2
	}
}

impl Eq for DistanceMatrix {}

impl PartialOrd for DistanceMatrix {
	fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
		Some(self.cmp(other))
	}
}

impl Ord for DistanceMatrix {
	fn cmp(&self, other: &Self) -> Ordering {
		self.distance
			.partial_cmp(&other.distance)
			.unwrap_or(Ordering::Equal)
			.then_with(|| self.index1.cmp(&other.index1))
			.then_with(|| self.index2.cmp(&other.index2))
	}
}

pub struct Amga2<T: Chromosome<T> + Clone> {
	archive_population: Vec<T>,
	parent_population: Vec<T>,
	offspring_population: Vec<T>,
	combined_population: Vec<T>,
	prototype: T,
	current_archive_size: usize,
	population_size: usize,
	archive_size: usize,
	eta_cross: f32,
	mutation_size: usize,
	crossover_probability: f32,
	mutation_probability: f32,
}

impl<T: Chromosome<T> + Clone> Amga2<T> {
	pub fn with_population_size(
		prototype: T,
		population_size: usize,
		eta_cross: f32,
		mutation_size: usize,
		crossover_probability: f32,
		mutation_probability: f32,
	) -> Self {
		let size = population_size.max(2);
		Self {
			archive_population: Vec::new(),
			parent_population: Vec::new(),
			offspring_population: Vec::new(),
			combined_population: Vec::new(),
			prototype,
			current_archive_size: 0,
			population_size: size,
			archive_size: size,
			eta_cross,
			mutation_size,
			crossover_probability,
			mutation_probability,
		}
	}

	pub fn new(
		prototype: T,
		eta_cross: f32,
		mutation_size: usize,
		crossover_probability: f32,
		mutation_probability: f32,
	) -> Self {
		Self::with_population_size(
			prototype,
			100,
			eta_cross,
			mutation_size,
			crossover_probability,
			mutation_probability,
		)
	}

	pub fn result(&self) -> Option<&T> {
		self.combined_population.first()
	}
}

impl<T: Chromosome<T> + Clone> Amga2<T> {
	fn assign_infinite_diversity(population: &mut [T], elite: &[usize]) {
		for &idx in elite {
			population[idx].set_diversity(f32::INFINITY);
		}
	}

	fn check_domination(a: &T, b: &T) -> i32 {
		match a.fitness().partial_cmp(&b.fitness()) {
			Some(Ordering::Less) => -1,
			Some(Ordering::Greater) => 1,
			_ => 0,
		}
	}

	fn extract_distinct_individuals(population: &[T], elite: &[usize]) -> Vec<usize> {
		let mut sorted: Vec<usize> = elite.to_vec();
		sorted.sort_by(|&e1, &e2| {
			population[e1]
				.fitness()
				.partial_cmp(&population[e2].fitness())
				.unwrap_or(Ordering::Equal)
		});
		let mut seen = HashSet::new();
		sorted.retain(|idx| seen.insert(*idx));
		sorted
	}

	fn assign_diversity_metric(population: &mut [T], elite: &[usize]) {
		if elite.len() <= 2 {
			Self::assign_infinite_diversity(population, elite);
			return;
		}

		let distinct = Self::extract_distinct_individuals(population, elite);
		let size = distinct.len();
		if size <= 2 {
			Self::assign_infinite_diversity(population, elite);
			return;
		}

		for &e in &distinct {
			population[e].set_diversity(0.0);
		}

		let val = population[distinct[size - 1]].difference(&population[distinct[0]]);
		if val == 0 {
			return;
		}
		let val_f = val as f32;

		for j in 0..size {
			if j == 0 {
				let diff = population[distinct[1]].difference(&population[distinct[0]]) as f32;
				let r = diff / val_f;
				let cur = population[distinct[0]].diversity();
				population[distinct[0]].set_diversity(cur + r * r);
			} else if j == size - 1 {
				let diff =
					population[distinct[j]].difference(&population[distinct[j - 1]]) as f32;
				let l = diff / val_f;
				let cur = population[distinct[j]].diversity();
				population[distinct[j]].set_diversity(cur + l * l);
			} else {
				let diff_l =
					population[distinct[j]].difference(&population[distinct[j - 1]]) as f32;
				let diff_r =
					population[distinct[j + 1]].difference(&population[distinct[j]]) as f32;
				let l = diff_l / val_f;
				let r = diff_r / val_f;
				let cur = population[distinct[j]].diversity();
				population[distinct[j]].set_diversity(cur + l * r);
			}
		}
	}

	fn extract_enns_population(
		mixed_population: &[T],
		pool: &mut VecDeque<usize>,
		desired_elite_size: usize,
	) -> VecDeque<usize> {
		let mixed_size = mixed_population.len();
		let mut seen_inf = HashSet::new();
		let filtered: Vec<usize> = pool
			.iter()
			.copied()
			.filter(|&idx| mixed_population[idx].diversity().is_infinite())
			.filter(|idx| seen_inf.insert(*idx))
			.collect();
		if desired_elite_size <= filtered.len() {
			return filtered.into_iter().take(desired_elite_size).collect();
		}

		let mut seen_elite = HashSet::new();
		let mut elite: Vec<usize> = pool
			.iter()
			.copied()
			.filter(|idx| seen_elite.insert(*idx))
			.collect();
		pool.clear();

		if desired_elite_size >= elite.len() {
			return elite.into_iter().collect();
		}

		let pool_size = elite.len();
		let mut distance = vec![vec![0.0_f32; pool_size]; pool_size];
		let mut original_array = vec![-1_isize; mixed_size];
		for (counter, &idx) in elite.iter().enumerate() {
			original_array[idx] = counter as isize;
		}

		let mut dist_array = Vec::with_capacity(pool_size * pool_size / 2);
		for i in 0..pool_size {
			for j in (i + 1)..pool_size {
				let d = mixed_population[elite[i]].difference(&mixed_population[elite[j]]) as f32;
				distance[i][j] = d;
				distance[j][i] = d;
				dist_array.push(DistanceMatrix {
					index1: elite[i],
					index2: elite[j],
					distance: d,
				});
			}
		}
		dist_array.sort();

		let mut idx = 0;
		while elite.len() > desired_elite_size && idx < dist_array.len() {
			let mut index1 = 0;
			let mut index2 = 0;
			let mut found = false;
			while idx < dist_array.len() {
				let temp = dist_array[idx];
				idx += 1;
				if original_array[temp.index1] != -1 && original_array[temp.index2] != -1 {
					index1 = temp.index1;
					index2 = temp.index2;
					found = true;
					break;
				}
			}
			if !found {
				break;
			}

			let inf1 = mixed_population[index1].diversity().is_infinite();
			let inf2 = mixed_population[index2].diversity().is_infinite();
			if inf1 && inf2 {
				continue;
			}

			let remove_idx = if inf1 {
				index2
			} else if inf2 {
				index1
			} else {
				let mut dist1 = f32::INFINITY;
				let mut dist2 = f32::INFINITY;
				let o1 = original_array[index1] as usize;
				let o2 = original_array[index2] as usize;
				for &e in &elite {
					if e != index1 && e != index2 {
						let oe = original_array[e] as usize;
						dist1 = dist1.min(distance[o1][oe]);
						dist2 = dist2.min(distance[o2][oe]);
					}
				}
				if dist1 < dist2 {
					index1
				} else {
					index2
				}
			};

			elite.retain(|&e| e != remove_idx);
			pool.push_back(remove_idx);
			original_array[remove_idx] = -1;
		}

		let mut result: VecDeque<usize> = elite.into_iter().collect();
		while result.len() > desired_elite_size {
			if let Some(temp) = result.pop_front() {
				pool.push_back(temp);
			}
		}
		result
	}
}

impl<T: Chromosome<T> + Clone> Amga2<T> {
	fn extract_best_rank(
		population: &[T],
		pool: &mut VecDeque<usize>,
		elite: &mut Vec<usize>,
	) -> bool {
		let Some(first) = pool.pop_front() else {
			return false;
		};
		elite.push(first);
		let mut remains = VecDeque::new();

		while let Some(index1) = pool.pop_front() {
			let mut flag = -1;
			let mut index2 = 0;
			while index2 < elite.len() {
				flag = Self::check_domination(&population[index1], &population[elite[index2]]);
				if flag == 1 {
					remains.push_back(elite[index2]);
					elite.remove(index2);
				} else if flag == -1 {
					break;
				} else {
					index2 += 1;
				}
			}
			if flag > -1 {
				elite.push(index1);
			} else {
				remains.push_back(index1);
			}
		}

		*pool = remains;
		true
	}

	fn fill_best_population(
		mixed_population: &mut [T],
		mixed_length: usize,
		population: &mut [T],
		population_length: usize,
	) {
		let mut pool: VecDeque<usize> = (0..mixed_length).collect();
		for &idx in &pool {
			mixed_population[idx].set_diversity(0.0);
		}
		let mut filled = Vec::with_capacity(population_length);
		let mut rank = 1_i32;

		while filled.len() < population_length {
			let mut elites = Vec::new();
			if !Self::extract_best_rank(mixed_population, &mut pool, &mut elites) {
				break;
			}
			for &idx in &elites {
				mixed_population[idx].set_rank(rank);
			}
			if rank == 1 {
				Self::assign_infinite_diversity(mixed_population, &elites);
			}
			rank += 1;

			if elites.len() + filled.len() < population_length {
				filled.extend(elites);
			} else {
				let mut elite_queue: VecDeque<usize> = elites.into_iter().collect();
				let temp = Self::extract_enns_population(
					mixed_population,
					&mut elite_queue,
					population_length - filled.len(),
				);
				filled.extend(temp);
			}
		}

		for (j, idx) in filled.into_iter().enumerate() {
			population[j] = mixed_population[idx].clone();
		}
	}

	fn fill_diverse_population(
		mixed_population: &mut [T],
		pool: &[usize],
		population: &mut [T],
		start_location: usize,
		desired_size: usize,
	) {
		Self::assign_diversity_metric(mixed_population, pool);
		let mut index_array = pool.to_vec();
		index_array.sort_by(|&e1, &e2| {
			mixed_population[e1]
				.diversity()
				.partial_cmp(&mixed_population[e2].diversity())
				.unwrap_or(Ordering::Equal)
		});
		let pool_size = index_array.len();
		for i in 0..desired_size.min(pool_size) {
			population[start_location + i] =
				mixed_population[index_array[pool_size - 1 - i]].clone();
		}
	}

	fn create_parent_population(&mut self) {
		let mut pool: VecDeque<usize> = (0..self.current_archive_size).collect();
		let mut selection_pool = Vec::new();
		let mut rank = 1_i32;

		while selection_pool.len() < self.population_size {
			let mut elite = Vec::new();
			if !Self::extract_best_rank(&self.archive_population, &mut pool, &mut elite) {
				break;
			}
			for i in elite {
				self.archive_population[i].set_rank(rank);
				selection_pool.push(i);
			}
			rank += 1;
		}

		let take_len = selection_pool.len().min(self.population_size);
		for j in 0..take_len {
			self.parent_population[j] = self.archive_population[selection_pool[j]].clone();
		}
		if take_len < self.population_size {
			Self::fill_diverse_population(
				&mut self.archive_population,
				&selection_pool,
				&mut self.parent_population,
				take_len,
				self.population_size - take_len,
			);
		}
	}

	fn update_archive_population(&mut self) {
		if self.current_archive_size + self.population_size <= self.archive_size {
			for i in 0..self.population_size {
				self.archive_population[self.current_archive_size + i] =
					self.offspring_population[i].clone();
			}
			self.current_archive_size += self.population_size;
		} else {
			for i in 0..self.current_archive_size {
				self.combined_population[i] = self.archive_population[i].clone();
			}
			for i in 0..self.population_size {
				self.combined_population[self.current_archive_size + i] =
					self.offspring_population[i].clone();
			}
			let mixed_len = self.current_archive_size + self.population_size;
			Self::fill_best_population(
				&mut self.combined_population,
				mixed_len,
				&mut self.archive_population,
				self.archive_size,
			);
			self.current_archive_size = self.archive_size;
		}

		for item in &mut self.archive_population {
			item.set_diversity(0.0);
		}
	}

	fn finalize_population(&mut self) {
		let mut pool: VecDeque<usize> = (0..self.current_archive_size)
			.filter(|&i| self.archive_population[i].fitness() >= 0.0)
			.collect();
		if !pool.is_empty() {
			let mut elite = Vec::new();
			Self::extract_best_rank(&self.archive_population, &mut pool, &mut elite);
			if elite.len() > self.population_size {
				for &idx in &elite {
					self.archive_population[idx].set_diversity(0.0);
				}
				Self::assign_infinite_diversity(&mut self.archive_population, &elite);
				let mut eq: VecDeque<usize> = elite.into_iter().collect();
				let kept = Self::extract_enns_population(
					&self.archive_population,
					&mut eq,
					self.population_size,
				);
				elite = kept.into_iter().collect();
			}
			self.current_archive_size = elite.len();
			for (i, idx) in elite.into_iter().enumerate() {
				self.combined_population[i] = self.archive_population[idx].clone();
			}
		} else {
			self.current_archive_size = 0;
		}
	}

	fn reform(&mut self) {
		if self.crossover_probability < 95.0 {
			self.crossover_probability += 1.0;
		} else if self.mutation_probability < 30.0 {
			self.mutation_probability += 1.0;
		}
	}
}

impl<T: Chromosome<T> + Clone + Send + Sync> Amga2<T> {
	fn initialize(&mut self) {
		let make = |count: usize| -> Vec<T> {
			(0..count)
				.into_par_iter()
				.map(|_| with_worker_rng(|rng| self.prototype.make_child_from_prototype(rng)))
				.collect()
		};
		self.archive_population = make(self.archive_size);
		self.parent_population = make(self.population_size);
		self.offspring_population = make(self.population_size);
		self.combined_population = make(self.archive_size + self.population_size);
	}

	fn create_offspring_population(&mut self) {
		let current_archive_size = self.current_archive_size;
		let eta_cross = self.eta_cross;
		let crossover_prob = self.crossover_probability;
		let archive = &self.archive_population;
		let parents = &self.parent_population;

		let new_offspring: Vec<T> = self
			.offspring_population
			.par_iter()
			.enumerate()
			.map(|(i, off)| {
				with_worker_rng(|rng| {
					let (r1, r2, r3) = if current_archive_size > 3 {
						let mut r1 = rng.random_range(0..current_archive_size);
						while r1 == i {
							r1 = rng.random_range(0..current_archive_size);
						}
						let mut r2 = rng.random_range(0..current_archive_size);
						while r2 == i || r2 == r1 {
							r2 = rng.random_range(0..current_archive_size);
						}
						let mut r3 = rng.random_range(0..current_archive_size);
						while r3 == i || r3 == r1 || r3 == r2 {
							r3 = rng.random_range(0..current_archive_size);
						}
						(r1, r2, r3)
					} else {
						(
							rng.random_range(0..current_archive_size),
							rng.random_range(0..current_archive_size),
							rng.random_range(0..current_archive_size),
						)
					};
					let mut child = off.crossover_de(
						&parents[i],
						&archive[r1],
						&archive[r2],
						&archive[r3],
						eta_cross,
						crossover_prob,
						rng,
					);
					child.set_rank(parents[i].rank());
					child
				})
			})
			.collect();
		self.offspring_population = new_offspring;
	}

	fn mutate_offspring_population(&mut self) {
		let mutation_size = self.mutation_size;
		let mutation_prob = self.mutation_probability;
		let denom = (self.current_archive_size.saturating_sub(1)).max(1) as f32;

		self.offspring_population.par_iter_mut().for_each(|child| {
			let p_mut =
				mutation_prob + (1.0_f32 - mutation_prob) * ((child.rank() - 1) as f32 / denom);
			with_worker_rng(|rng| {
				child.mutation(mutation_size, p_mut, rng);
			});
		});
	}

	pub fn run(&mut self, max_repeat: usize, min_fitness: f32) {
		let criteria_len = self.prototype.objectives().len();
		let seed = (self.population_size as u64)
			.wrapping_mul(31)
			.wrapping_add(criteria_len as u64);
		seed_worker_threads(seed);

		self.initialize();
		self.current_archive_size = self.population_size;

		let mut current_generation = 0_usize;
		let mut best_not_enhance = 0_usize;
		let mut last_best_fit = 0.0_f32;

		loop {
			if current_generation > 0 {
				let best_fit = self.result().map_or(0.0, |b| b.fitness());
				print!("\r\x1b[KFitness: {:>10.4} \t Generation: {}", best_fit, current_generation);
				let _ = io::stdout().flush();

				if best_fit > min_fitness {
					self.finalize_population();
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

			self.create_parent_population();
			self.create_offspring_population();
			self.mutate_offspring_population();
			self.update_archive_population();
			current_generation += 1;
		}
	}
}

impl<T: Chromosome<T> + Clone> fmt::Display for Amga2<T> {
	fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
		write!(f, "Archive-based Micro Genetic Algorithm (AMGA2)")
	}
}

impl<T: Chromosome<T> + Clone + Send + Sync> Algorithm<T> for Amga2<T> {
	fn run(&mut self, max_repeat: usize, min_fitness: f32) {
		let label = self.to_string();
		print_and_run(&label, max_repeat, min_fitness, |r, f| {
			Amga2::run(self, r, f)
		});
	}
	fn result_chromosome(&self) -> T {
		self.result().unwrap().clone()
	}
}
