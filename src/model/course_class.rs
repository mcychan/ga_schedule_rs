#[derive(Clone, Debug)]
pub struct CourseClass {
	pub id: usize,
	pub professor_id: i32,
	pub course_id: i32,
	pub group_ids: Vec<i32>,
	pub number_of_seats: i32,
	pub lab_required: bool,
	pub duration: usize,
}

impl CourseClass {
	pub fn new(
		id: usize,
		professor_id: i32,
		course_id: i32,
		group_ids: Vec<i32>,
		number_of_seats: i32,
		lab_required: bool,
		duration: usize,
	) -> Self {
		Self {
			id,
			professor_id,
			course_id,
			group_ids,
			number_of_seats,
			lab_required,
			duration,
		}
	}

	pub fn groups_overlap(&self, other: &CourseClass) -> bool {
		self.group_ids
			.iter()
			.any(|gid| other.group_ids.contains(gid))
	}

	pub fn professor_overlaps(&self, other: &CourseClass) -> bool {
		self.professor_id == other.professor_id
	}
}
