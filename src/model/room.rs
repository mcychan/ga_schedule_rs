#[derive(Clone, Debug)]
pub struct Room {
	pub id: usize,
	pub name: String,
	pub lab: bool,
	pub number_of_seats: i32,
}

impl Room {
	pub fn new(id: usize, name: impl Into<String>, lab: bool, number_of_seats: i32) -> Self {
		Self {
			id,
			name: name.into(),
			lab,
			number_of_seats,
		}
	}
}
