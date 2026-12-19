#[derive(Clone, Debug, Eq)]
pub struct StudentsGroup {
	pub id: i32,
	pub name: String,
	pub number_of_students: i32,
	pub course_classes: Vec<usize>,
}

impl StudentsGroup {
	pub fn new(id: i32, name: impl Into<String>, number_of_students: i32) -> Self {
		Self {
			id,
			name: name.into(),
			number_of_students,
			course_classes: Vec::new(),
		}
	}

	pub fn add_class(&mut self, course_class_id: usize) {
		self.course_classes.push(course_class_id);
	}
}

impl PartialEq for StudentsGroup {
	fn eq(&self, other: &Self) -> bool {
		self.id == other.id
	}
}
