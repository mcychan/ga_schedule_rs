#[derive(Clone, Debug, Eq)]
pub struct Professor {
	pub id: i32,
	pub name: String,
	pub course_classes: Vec<usize>,
}

impl Professor {
	pub fn new(id: i32, name: impl Into<String>) -> Self {
		Self {
			id,
			name: name.into(),
			course_classes: Vec::new(),
		}
	}

	pub fn add_course_class(&mut self, course_class_id: usize) {
		self.course_classes.push(course_class_id);
	}
}

impl PartialEq for Professor {
	fn eq(&self, other: &Self) -> bool {
		self.id == other.id
	}
}
