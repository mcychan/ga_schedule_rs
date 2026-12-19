use crate::json::{parse_json, JsonValue};
use crate::model::course::Course;
use crate::model::course_class::CourseClass;
use crate::model::professor::Professor;
use crate::model::room::Room;
use crate::model::students_group::StudentsGroup;
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

#[derive(Clone, Debug, Default)]
pub struct Configuration {
	professors: BTreeMap<i32, Professor>,
	student_groups: BTreeMap<i32, StudentsGroup>,
	courses: BTreeMap<i32, Course>,
	rooms: BTreeMap<usize, Room>,
	course_classes: Vec<CourseClass>,
	is_empty: bool,
}

impl Configuration {
	pub fn new() -> Self {
		Self {
			is_empty: true,
			..Default::default()
		}
	}

	pub fn get_professor_by_id(&self, id: i32) -> Option<&Professor> {
		self.professors.get(&id)
	}

	pub fn number_of_professors(&self) -> usize {
		self.professors.len()
	}

	pub fn get_students_group_by_id(&self, id: i32) -> Option<&StudentsGroup> {
		self.student_groups.get(&id)
	}

	pub fn number_of_student_groups(&self) -> usize {
		self.student_groups.len()
	}

	pub fn get_course_by_id(&self, id: i32) -> Option<&Course> {
		self.courses.get(&id)
	}

	pub fn number_of_courses(&self) -> usize {
		self.courses.len()
	}

	pub fn get_room_by_id(&self, id: usize) -> Option<&Room> {
		self.rooms.get(&id)
	}

	pub fn number_of_rooms(&self) -> usize {
		self.rooms.len()
	}

	pub fn course_classes(&self) -> &[CourseClass] {
		&self.course_classes
	}

	pub fn number_of_course_classes(&self) -> usize {
		self.course_classes.len()
	}

	pub fn is_empty(&self) -> bool {
		self.is_empty
	}

	pub fn parse_file(&mut self, path: &Path) -> Result<(), String> {
		let content = fs::read_to_string(path)
			.map_err(|e| format!("Failed to read {}: {e}", path.display()))?;
		self.parse(&content)
	}
}

impl Configuration {
	pub fn parse(&mut self, json: &str) -> Result<(), String> {
		self.professors.clear();
		self.student_groups.clear();
		self.courses.clear();
		self.rooms.clear();
		self.course_classes.clear();

		let root = parse_json(json)?;
		let items = root
			.as_array()
			.ok_or("Expected top-level JSON array in configuration")?;

		let mut next_room_id = 0_usize;
		let mut next_class_id = 0_usize;

		for item in items {
			let entries = item
				.as_object()
				.ok_or("Expected object entry in configuration array")?;
			for (key, val) in entries {
				match key.as_str() {
					"prof" => {
						if let Some(p) = Self::parse_professor(val) {
							self.professors.insert(p.id, p);
						}
					}
					"course" => {
						if let Some(c) = Self::parse_course(val) {
							self.courses.insert(c.id, c);
						}
					}
					"room" => {
						if let Some(r) = Self::parse_room(next_room_id, val) {
							self.rooms.insert(r.id, r);
							next_room_id += 1;
						}
					}
					"group" => {
						if let Some(g) = Self::parse_students_group(val) {
							self.student_groups.insert(g.id, g);
						}
					}
					"class" => {
						if let Some(cc) = self.parse_course_class(next_class_id, val) {
							self.course_classes.push(cc);
							next_class_id += 1;
						}
					}
					_ => {}
				}
			}
		}

		self.is_empty = false;
		Ok(())
	}

	fn parse_professor(val: &JsonValue) -> Option<Professor> {
		let id = val.get("id")?.as_i64()? as i32;
		let name = val.get("name")?.as_str()?;
		Some(Professor::new(id, name))
	}

	fn parse_students_group(val: &JsonValue) -> Option<StudentsGroup> {
		let id = val.get("id")?.as_i64()? as i32;
		let name = val.get("name")?.as_str()?;
		let size = val.get("size")?.as_i64()? as i32;
		Some(StudentsGroup::new(id, name, size))
	}

	fn parse_course(val: &JsonValue) -> Option<Course> {
		let id = val.get("id")?.as_i64()? as i32;
		let name = val.get("name")?.as_str()?;
		Some(Course::new(id, name))
	}

	fn parse_room(id: usize, val: &JsonValue) -> Option<Room> {
		let lab = val.get("lab").and_then(|v| v.as_bool()).unwrap_or(false);
		let name = val.get("name")?.as_str()?;
		let size = val.get("size")?.as_i64()? as i32;
		Some(Room::new(id, name, lab, size))
	}

	fn parse_course_class(&mut self, id: usize, val: &JsonValue) -> Option<CourseClass> {
		let entries = val.as_object()?;
		let mut pid = 0_i32;
		let mut cid = 0_i32;
		let mut dur = 1_usize;
		let mut lab = false;
		let mut group_ids = Vec::new();
		let mut seats = 0_i32;

		for (key, field) in entries {
			match key.as_str() {
				"professor" => pid = field.as_i64()? as i32,
				"course" => cid = field.as_i64()? as i32,
				"lab" => lab = field.as_bool().unwrap_or(false),
				"duration" => dur = (field.as_i64()? as usize).max(1),
				"group" | "groups" => {
					if let Some(arr) = field.as_array() {
						for item in arr {
							if let Some(gid) = item.as_i64() {
								let gid = gid as i32;
								if let Some(g) = self.student_groups.get_mut(&gid) {
									g.add_class(id);
									seats += g.number_of_students;
									group_ids.push(gid);
								}
							}
						}
					} else if let Some(gid) = field.as_i64() {
						let gid = gid as i32;
						if let Some(g) = self.student_groups.get_mut(&gid) {
							g.add_class(id);
							seats += g.number_of_students;
							group_ids.push(gid);
						}
					}
				}
				_ => {}
			}
		}

		if !self.courses.contains_key(&cid) {
			return None;
		}
		let prof = self.professors.get_mut(&pid)?;
		prof.add_course_class(id);

		Some(CourseClass::new(id, pid, cid, group_ids, seats, lab, dur))
	}
}
