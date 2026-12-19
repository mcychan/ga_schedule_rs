use crate::model::constant::DAY_HOURS;

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct Reservation {
	pub day: usize,
	pub time: usize,
	pub room: usize,
	nr: usize,
}

impl Reservation {
	pub fn new(nr: usize, day: usize, time: usize, room: usize) -> Self {
		Self {
			day,
			time,
			room,
			nr,
		}
	}

	pub fn from_hash(nr: usize, hash_code: usize) -> Self {
		let day_size = DAY_HOURS * nr;
		let day = hash_code / day_size;
		let rem = hash_code - (day * day_size);
		let room = rem / DAY_HOURS;
		let time = rem % DAY_HOURS;
		Self {
			day,
			time,
			room,
			nr,
		}
	}

	pub fn encode(nr: usize, day: usize, time: usize, room: usize) -> usize {
		day * DAY_HOURS * nr + room * DAY_HOURS + time
	}

	pub fn hash_code(&self) -> usize {
		Self::encode(self.nr, self.day, self.time, self.room)
	}
}
