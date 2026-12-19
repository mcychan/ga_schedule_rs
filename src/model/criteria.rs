use crate::model::constant::DAY_HOURS;
use crate::model::course_class::CourseClass;
use crate::model::room::Room;

pub const WEIGHTS: [f32; 5] = [0.0, 0.5, 0.5, 0.0, 0.0];

pub fn is_room_overlapped(slots: &[Vec<usize>], reservation_hash: usize, dur: usize) -> bool {
	for i in 0..dur {
		if slots[reservation_hash + i].len() > 1 {
			return true;
		}
	}
	false
}

pub fn is_seat_enough(room: &Room, cc: &CourseClass) -> bool {
	room.number_of_seats >= cc.number_of_seats
}

pub fn is_computer_enough(room: &Room, cc: &CourseClass) -> bool {
	!cc.lab_required || (cc.lab_required && room.lab)
}

pub fn is_overlapped_prof_student_grp(
	slots: &[Vec<usize>],
	course_classes: &[CourseClass],
	cc: &CourseClass,
	number_of_rooms: usize,
	mut time_id: usize,
) -> (bool, bool) {
	let mut po = false;
	let mut go = false;
	let dur = cc.duration;

	for _ in 0..number_of_rooms {
		for j in (0..dur).rev() {
			for &cc1_id in &slots[time_id + j] {
				if cc.id != cc1_id {
					let cc1 = &course_classes[cc1_id];
					if !po && cc.professor_overlaps(cc1) {
						po = true;
					}
					if !go && cc.groups_overlap(cc1) {
						go = true;
					}
					if po && go {
						return (true, true);
					}
				}
			}
		}
		time_id += DAY_HOURS;
	}

	(po, go)
}
