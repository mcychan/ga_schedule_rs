use crate::ga::chromosome::Chromosome;
use rand::{rngs::StdRng, RngExt};

pub fn sample_gaussian(rng: &mut StdRng) -> f64 {
	let u1 = rng.random_range(f64::MIN_POSITIVE..1.0_f64);
	let u2 = rng.random_range(0.0_f64..1.0_f64);
	(-2.0_f64 * u1.ln()).sqrt() * (2.0_f64 * std::f64::consts::PI * u2).cos()
}

pub struct LevyFlights {
	chromlen: usize,
	beta: f64,
	sigma_u: f64,
	sigma_v: f64,
}

impl LevyFlights {
	pub fn new(chromlen: usize) -> Self {
		let beta = 1.5_f64;
		let num = Self::gamma(1.0 + beta) * (std::f64::consts::PI * beta / 2.0).sin();
		let den = Self::gamma((1.0 + beta) / 2.0) * beta * 2.0_f64.powf((beta - 1.0) / 2.0);
		let sigma_u = (num / den).powf(1.0 / beta);
		Self {
			chromlen,
			beta,
			sigma_u,
			sigma_v: 1.0,
		}
	}

	fn gamma(z: f64) -> f64 {
		if z < 0.5 {
			return std::f64::consts::PI / (std::f64::consts::PI * z).sin() / Self::gamma(1.0 - z);
		}
		let coef = [
			1.000000000190015_f64,
			76.18009172947146,
			-86.50532032941677,
			24.01409824083091,
			-1.231739572450155,
			0.1208650973866179e-2,
			-0.5395239384953e-5,
		];
		let zz = z - 1.0;
		let b = zz + 5.5;
		let mut sum = coef[0];
		for (i, &c) in coef.iter().enumerate().skip(1) {
			sum += c / (zz + i as f64);
		}
		let log_sqrt_two_pi = 0.91893853320467274178_f64;
		(log_sqrt_two_pi + sum.ln() - b + b.ln() * (zz + 0.5)).exp()
	}

	pub fn optimum<T: Chromosome<T>>(&self, local_val: &mut [f32], chromosome: &mut T) -> Vec<f32> {
		let mut local_best = chromosome.make_empty_from_prototype(None);
		local_best.update_positions(local_val);

		if local_best.dominates(chromosome) {
			chromosome.update_positions(local_val);
			return local_val.to_vec();
		}

		let mut positions = vec![0.0_f32; self.chromlen];
		chromosome.extract_positions(&mut positions);
		positions
	}

	pub fn update_position<T: Chromosome<T>>(
		&self,
		chromosome: &mut T,
		current_position: &mut [Vec<f32>],
		i: usize,
		g_best: Option<Vec<f32>>,
		rng: &mut StdRng,
	) -> Vec<f32> {
		let cur_pos = current_position[i].clone();
		let u = sample_gaussian(rng) * self.sigma_u;
		let v = sample_gaussian(rng) * self.sigma_v;
		let s = u / v.abs().powf(1.0 / self.beta);

		let mut g_best = match g_best {
			None => {
				let mut gb = vec![0.0_f32; self.chromlen];
				chromosome.extract_positions(&mut gb);
				gb
			}
			Some(mut gb) => self.optimum(&mut gb, chromosome),
		};

		for j in 0..self.chromlen {
			let step = sample_gaussian(rng) * 0.01 * s * (cur_pos[j] - g_best[j]) as f64;
			current_position[i][j] += step as f32;
		}

		current_position[i] = self.optimum(&mut current_position[i], chromosome);
		let _ = &mut g_best;
		g_best
	}

	pub fn update_positions<T: Chromosome<T>>(
		&self,
		population: &mut [T],
		population_size: usize,
		current_position: &mut [Vec<f32>],
		mut g_best: Option<Vec<f32>>,
		rng: &mut StdRng,
	) -> Option<Vec<f32>> {
		for i in (population_size / 2)..population_size {
			g_best = Some(self.update_position(
				&mut population[i],
				current_position,
				i,
				g_best,
				rng,
			));
		}
		g_best
	}
}
