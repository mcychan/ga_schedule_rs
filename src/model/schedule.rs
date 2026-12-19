use crate::ga::chromosome::Chromosome;
use crate::ga::nsga_iii::with_worker_rng;
use crate::model::configuration::Configuration;
use crate::model::constant::{DAYS_NUM, DAY_HOURS};
use crate::model::criteria::{
	is_computer_enough, is_overlapped_prof_student_grp, is_room_overlapped, is_seat_enough, WEIGHTS,
};
use crate::model::reservation::Reservation;
use rand::{rngs::StdRng, RngExt};
use std::sync::Arc;

#[derive(Clone, Debug)]
pub struct Schedule {
	configuration: Arc<Configuration>,
	fitness: f32,
	criteria: Vec<bool>,
	slots: Vec<Vec<usize>>,
	classes: Vec<Option<usize>>,
	diversity: f32,
	rank: i32,
	converted_objectives: Vec<f32>,
	objectives: Vec<f32>,
}

impl Schedule {
	pub fn new(configuration: Arc<Configuration>) -> Self {
		let nr = configuration.number_of_rooms();
		let n_classes = configuration.number_of_course_classes();
		let total_slots = DAYS_NUM * DAY_HOURS * nr;

		Self {
			configuration,
			fitness: 0.0,
			criteria: vec![false; n_classes * WEIGHTS.len()],
			slots: vec![Vec::new(); total_slots],
			classes: vec![None; n_classes],
			diversity: 0.0,
			rank: 0,
			converted_objectives: Vec::new(),
			objectives: vec![0.0; WEIGHTS.len()],
		}
	}

	fn copy_setup(&self) -> Self {
		Self::new(Arc::clone(&self.configuration))
	}

	pub fn configuration(&self) -> &Configuration {
		&self.configuration
	}

	pub fn classes(&self) -> &[Option<usize>] {
		&self.classes
	}

	pub fn criteria(&self) -> &[bool] {
		&self.criteria
	}

	pub fn slots(&self) -> &[Vec<usize>] {
		&self.slots
	}

	fn repair(
		&mut self,
		class_id: usize,
		old_res_hash: Option<usize>,
		new_res: Option<Reservation>,
		rng: Option<&mut StdRng>,
	) {
		let cc = &self.configuration.course_classes()[class_id];
		let dur = cc.duration;
		let nr = self.configuration.number_of_rooms();

		if let Some(old_idx) = old_res_hash {
			for j in 0..dur {
				self.slots[old_idx + j].retain(|&id| id != class_id);
			}
		}

		let res2 = new_res.unwrap_or_else(|| {
			let rng = rng.expect("rng required when new_res is None");
			let day = rng.random_range(0..DAYS_NUM);
			let room = rng.random_range(0..nr);
			let max_time = DAY_HOURS.saturating_sub(dur).max(1);
			let time = rng.random_range(0..max_time);
			Reservation::new(nr, day, time, room)
		});

		let new_hash = res2.hash_code();
		for j in 0..dur {
			self.slots[new_hash + j].push(class_id);
		}
		self.classes[class_id] = Some(new_hash);
	}
}

impl Schedule {
	fn make_new_from_prototype_inner(
		&self,
		mut positions: Option<&mut Vec<f32>>,
		rng: &mut StdRng,
	) -> Self {
		let mut new_chromosome = self.copy_setup();
		let nr = self.configuration.number_of_rooms();

		for cc in self.configuration.course_classes() {
			let dur = cc.duration;
			let day = rng.random_range(0..DAYS_NUM);
			let room = rng.random_range(0..nr);
			let max_time = DAY_HOURS.saturating_sub(dur).max(1);
			let time = rng.random_range(0..max_time);
			let res = Reservation::new(nr, day, time, room);

			if let Some(pos) = positions.as_deref_mut() {
				pos.push(res.day as f32);
				pos.push(res.room as f32);
				pos.push(res.time as f32);
			}

			let hash = res.hash_code();
			for i in 0..dur {
				new_chromosome.slots[hash + i].push(cc.id);
			}
			new_chromosome.classes[cc.id] = Some(hash);
		}

		new_chromosome.calculate_fitness();
		new_chromosome
	}

	pub fn calculate_fitness(&mut self) {
		self.objectives.fill(0.0);
		let mut score = 0.0_f32;
		let nr = self.configuration.number_of_rooms();
		let day_size = DAY_HOURS * nr;
		let course_classes = self.configuration.course_classes();

		for (class_id, cc) in course_classes.iter().enumerate() {
			let res_hash = match self.classes[class_id] {
				Some(h) => h,
				None => continue,
			};
			let res = Reservation::from_hash(nr, res_hash);
			let ci = class_id * WEIGHTS.len();

			let ro = is_room_overlapped(&self.slots, res_hash, cc.duration);
			self.criteria[ci] = !ro;

			let room = self
				.configuration
				.get_room_by_id(res.room)
				.expect("valid room id");
			self.criteria[ci + 1] = is_seat_enough(room, cc);
			self.criteria[ci + 2] = is_computer_enough(room, cc);

			let (po, go) = is_overlapped_prof_student_grp(
				&self.slots,
				course_classes,
				cc,
				nr,
				res.day * day_size + res.time,
			);
			self.criteria[ci + 3] = !po;
			self.criteria[ci + 4] = !go;

			for i in 0..WEIGHTS.len() {
				if self.criteria[ci + i] {
					score += 1.0;
				} else {
					score += WEIGHTS[i];
					self.objectives[i] += if WEIGHTS[i] > 0.0 { 1.0 } else { 2.0 };
				}
			}
		}

		self.fitness = if self.criteria.is_empty() {
			1.0
		} else {
			score / self.criteria.len() as f32
		};
	}
}

impl Chromosome<Schedule> for Schedule {
	fn make_new_from_prototype(&self) -> Schedule {
		with_worker_rng(|rng| self.make_child_from_prototype(rng))
	}

	fn make_child_from_prototype(&self, rng: &mut StdRng) -> Schedule {
		self.make_new_from_prototype_inner(None, rng)
	}

	fn make_new_from_prototype_with_positions(
		&self,
		positions: &mut Vec<f32>,
		rng: &mut StdRng,
	) -> Schedule {
		self.make_new_from_prototype_inner(Some(positions), rng)
	}

	fn make_empty_from_prototype(&self, mut bounds: Option<&mut Vec<i32>>) -> Schedule {
		let new_chromosome = self.copy_setup();
		let nr = self.configuration.number_of_rooms();
		if let Some(b) = bounds.as_deref_mut() {
			for cc in self.configuration.course_classes() {
				b.push((DAYS_NUM - 1) as i32);
				b.push((nr - 1) as i32);
				b.push((DAY_HOURS - 1 - cc.duration) as i32);
			}
		}
		new_chromosome
	}

	fn fitness(&self) -> f32 {
		self.fitness
	}

	fn crossover(
		&self,
		mother: &Schedule,
		number_of_crossover_points: usize,
		crossover_probability: f32,
		rng: &mut StdRng,
	) -> Schedule {
		if (rng.random_range(0..100) as f32) > crossover_probability {
			return self.clone();
		}

		let mut n = self.copy_setup();
		let size = self.classes.len();
		if size == 0 {
			return n;
		}

		let mut cp = vec![false; size];
		let points = number_of_crossover_points.min(size);
		for _ in 0..points {
			loop {
				let p = rng.random_range(0..size);
				if !cp[p] {
					cp[p] = true;
					break;
				}
			}
		}

		let mut first = rng.random_range(0..2) == 0;
		let course_classes = self.configuration.course_classes();
		for i in 0..size {
			let hash = if first {
				self.classes[i].expect("assigned class")
			} else {
				mother.classes[i].expect("assigned class")
			};
			n.classes[i] = Some(hash);
			let dur = course_classes[i].duration;
			for j in 0..dur {
				n.slots[hash + j].push(i);
			}
			if cp[i] {
				first = !first;
			}
		}

		n.calculate_fitness();
		n
	}

	fn crossover_de(
		&self,
		parent: &Schedule,
		r1: &Schedule,
		r2: &Schedule,
		r3: &Schedule,
		eta_cross: f32,
		crossover_probability: f32,
		rng: &mut StdRng,
	) -> Schedule {
		self.crossover_de_impl(parent, r1, r2, r3, eta_cross, crossover_probability, rng)
	}

	fn mutation(&mut self, mutation_size: usize, mutation_probability: f32, rng: &mut StdRng) {
		if (rng.random_range(0..100) as f32) > mutation_probability {
			return;
		}
		let number_of_classes = self.classes.len();
		if number_of_classes == 0 {
			return;
		}
		for _ in 0..mutation_size {
			let mpos = rng.random_range(0..number_of_classes);
			let old_hash = self.classes[mpos];
			self.repair(mpos, old_hash, None, Some(rng));
		}
		self.calculate_fitness();
	}

	fn objectives(&self) -> &[f32] {
		&self.objectives
	}

	fn converted_objectives(&self) -> &[f32] {
		&self.converted_objectives
	}

	fn converted_objectives_mut(&mut self) -> &mut [f32] {
		&mut self.converted_objectives
	}

	fn resize_converted_objectives(&mut self, num_obj: usize) {
		self.converted_objectives.resize(num_obj, 0.0);
	}

	fn dominates(&self, other: &Schedule) -> bool {
		let mut better = false;
		for (a, b) in self.objectives.iter().zip(other.objectives.iter()) {
			if a > b {
				return false;
			}
			if a < b {
				better = true;
			}
		}
		better
	}

	fn difference(&self, other: &Schedule) -> i32 {
		self.criteria
			.iter()
			.zip(other.criteria.iter())
			.filter(|(a, b)| **a ^ **b)
			.count() as i32
	}

	fn diversity(&self) -> f32 {
		self.diversity
	}

	fn set_diversity(&mut self, diversity: f32) {
		self.diversity = diversity;
	}

	fn rank(&self) -> i32 {
		self.rank
	}

	fn set_rank(&mut self, rank: i32) {
		self.rank = rank;
	}

	fn extract_positions(&self, positions: &mut [f32]) {
		let nr = self.configuration.number_of_rooms();
		let mut i = 0;
		for &hash_opt in &self.classes {
			let res = Reservation::from_hash(nr, hash_opt.expect("assigned"));
			positions[i] = res.day as f32;
			positions[i + 1] = res.room as f32;
			positions[i + 2] = res.time as f32;
			i += 3;
		}
	}

	fn update_positions(&mut self, positions: &mut [f32]) {
		let nr = self.configuration.number_of_rooms();
		let num_classes = self.configuration.number_of_course_classes();
		let mut i = 0;
		for class_id in 0..num_classes {
			let dur = self.configuration.course_classes()[class_id].duration;
			let day = ((positions[i] as isize) % (DAYS_NUM as isize)).unsigned_abs();
			let room = ((positions[i + 1] as isize) % (nr as isize)).unsigned_abs();
			let max_time = DAY_HOURS.saturating_sub(dur).max(1) as isize;
			let time = ((positions[i + 2] as isize) % max_time).unsigned_abs();

			let res2 = Reservation::new(nr, day, time, room);
			let old_hash = self.classes[class_id];
			self.repair(class_id, old_hash, Some(res2), None);

			positions[i] = res2.day as f32;
			positions[i + 1] = res2.room as f32;
			positions[i + 2] = res2.time as f32;
			i += 3;
		}
		self.calculate_fitness();
	}
}

impl Schedule {
	fn clamp_coord(val: isize, max_exclusive: usize) -> usize {
		if val < 0 {
			0
		} else if (val as usize) >= max_exclusive {
			max_exclusive - 1
		} else {
			val as usize
		}
	}
}

impl Schedule {
	pub fn crossover_de_impl(
		&self,
		parent: &Schedule,
		r1: &Schedule,
		r2: &Schedule,
		r3: &Schedule,
		eta_cross: f32,
		crossover_probability: f32,
		rng: &mut StdRng,
	) -> Schedule {
		let size = self.classes.len();
		if size == 0 {
			return self.copy_setup();
		}
		let jrand = rng.random_range(0..size);
		let mut n = self.copy_setup();
		let nr = self.configuration.number_of_rooms();
		let course_classes = self.configuration.course_classes();

		for (i, cc) in course_classes.iter().enumerate() {
			if (rng.random_range(0..100) as f32) > crossover_probability || i == jrand {
				let res1 = Reservation::from_hash(nr, r1.classes[i].expect("assigned"));
				let res2 = Reservation::from_hash(nr, r2.classes[i].expect("assigned"));
				let res3 = Reservation::from_hash(nr, r3.classes[i].expect("assigned"));

				let day = Self::clamp_coord(
					(res3.day as f32 + eta_cross * (res1.day as f32 - res2.day as f32)) as isize,
					DAYS_NUM,
				);
				let room = Self::clamp_coord(
					(res3.room as f32 + eta_cross * (res1.room as f32 - res2.room as f32)) as isize,
					nr,
				);
				let max_time = DAY_HOURS.saturating_sub(cc.duration).max(1);
				let time = Self::clamp_coord(
					(res3.time as f32 + eta_cross * (res1.time as f32 - res2.time as f32)) as isize,
					max_time,
				);

				let res = Reservation::new(nr, day, time, room);
				let hash = res.hash_code();
				for j in 0..cc.duration {
					n.slots[hash + j].push(i);
				}
				n.classes[i] = Some(hash);
			} else {
				let hash = parent.classes[i].expect("assigned");
				for j in 0..cc.duration {
					n.slots[hash + j].push(i);
				}
				n.classes[i] = Some(hash);
			}
		}

		n.calculate_fitness();
		n
	}
}
