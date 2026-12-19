use rand::prelude::StdRng;

pub trait Chromosome<T>: Sized {
	fn make_new_from_prototype(&self) -> T;
	fn make_child_from_prototype(&self, rng: &mut StdRng) -> T;
	fn fitness(&self) -> f32;
	fn crossover(&self, mother: &T, number_of_crossover_points: usize, crossover_probability: f32, rng: &mut StdRng) -> T;
	fn mutation(&mut self, mutation_size: usize, mutation_probability: f32, rng: &mut StdRng);
	fn objectives(&self) -> &[f32];
	fn converted_objectives(&self) -> &[f32];
	fn converted_objectives_mut(&mut self) -> &mut [f32];
	fn resize_converted_objectives(&mut self, num_obj: usize);
	fn dominates(&self, other: &T) -> bool;
	fn make_new_from_prototype_with_positions(&self, positions: &mut Vec<f32>, rng: &mut StdRng) -> T;
	fn make_empty_from_prototype(&self, bounds: Option<&mut Vec<i32>>) -> T;
	#[allow(clippy::too_many_arguments)]
	fn crossover_de(
		&self,
		parent: &T,
		r1: &T,
		r2: &T,
		r3: &T,
		eta_cross: f32,
		crossover_probability: f32,
		rng: &mut StdRng,
	) -> T;
	fn difference(&self, other: &T) -> i32;
	fn diversity(&self) -> f32;
	fn set_diversity(&mut self, diversity: f32);
	fn rank(&self) -> i32;
	fn set_rank(&mut self, rank: i32);
	fn extract_positions(&self, positions: &mut [f32]);
	fn update_positions(&mut self, positions: &mut [f32]);
}