use crate::json::escape_json;
use crate::model::constant::{DAYS_NUM, DAY_HOURS};
use crate::model::reservation::Reservation;
use crate::model::room::Room;
use crate::model::schedule::Schedule;
use std::collections::HashMap;
use std::fmt::Write as _;

const ROOM_COLUMN_NUMBER: usize = DAYS_NUM + 1;
const ROOM_ROW_NUMBER: usize = DAY_HOURS + 1;

const CRITERIAS: [char; 5] = ['R', 'S', 'L', 'P', 'G'];
const PERIODS: [&str; 13] = [
	"",
	"9 - 10",
	"10 - 11",
	"11 - 12",
	"12 - 13",
	"13 - 14",
	"14 - 15",
	"15 - 16",
	"16 - 17",
	"17 - 18",
	"18 - 19",
	"19 - 20",
	"20 - 21",
];
const WEEK_DAYS: [&str; 5] = ["MON", "TUE", "WED", "THU", "FRI"];

fn get_room_json(room: &Room) -> String {
	format!(
		"\"Room {}\": {{\"Id\":{},\"Name\":\"{}\",\"Lab\":{},\"NumberOfSeats\":{}}}",
		room.id,
		room.id,
		escape_json(&room.name),
		room.lab,
		room.number_of_seats
	)
}

type SlotTable = HashMap<(usize, usize), [i32; ROOM_COLUMN_NUMBER]>;
type TimeTable = HashMap<(usize, usize), Vec<Option<String>>>;

fn generate_time_table(solution: &Schedule, slot_table: &mut SlotTable) -> TimeTable {
	let config = solution.configuration();
	let nr = config.number_of_rooms();
	let mut time_table: TimeTable = HashMap::new();
	let mut ci = 0;

	for (class_id, cc) in config.course_classes().iter().enumerate() {
		let Some(res_hash) = solution.classes()[class_id] else {
			ci += CRITERIAS.len();
			continue;
		};
		let res = Reservation::from_hash(nr, res_hash);
		let day = res.day + 1;
		let time = res.time + 1;
		let room = res.room;

		let key = (time, room);
		let room_duration = slot_table.entry(key).or_insert([0; ROOM_COLUMN_NUMBER]);
		room_duration[day] = cc.duration as i32;

		for m in 1..cc.duration {
			let next_row = (time + m, room);
			let next_dur = slot_table.entry(next_row).or_insert([0; ROOM_COLUMN_NUMBER]);
			if next_dur[day] < 1 {
				next_dur[day] = -1;
			}
		}

		let course_name = config
			.get_course_by_id(cc.course_id)
			.map_or("", |c| c.name.as_str());
		let prof_name = config
			.get_professor_by_id(cc.professor_id)
			.map_or("", |p| p.name.as_str());
		let groups: Vec<&str> = cc
			.group_ids
			.iter()
			.filter_map(|&gid| config.get_students_group_by_id(gid).map(|g| g.name.as_str()))
			.collect();

		let mut sb = String::new();
		let _ = write!(
			sb,
			"\"Course\": \"{}\", \"Professor\": \"{}\", \"Groups\": \"{}\", ",
			escape_json(course_name),
			escape_json(prof_name),
			escape_json(&groups.join("/"))
		);
		if cc.lab_required {
			sb.push_str("\"Lab\": true, ");
		}
		sb.push_str("\"Remarks\": [");
		for i in 0..CRITERIAS.len() {
			sb.push('{');
			let ok = solution.criteria()[ci + i];
			let descr = match i {
				0 => format!("Current room has {}overlapping", if ok { "no " } else { "" }),
				1 => format!("Current room has {}enough seats", if ok { "" } else { "not " }),
				2 => format!(
					"Current room with {}enough computers if they are required",
					if ok { "" } else { "not " }
				),
				3 => format!("Professors have {}overlapping classes", if ok { "no " } else { "" }),
				_ => format!(
					"Student groups has {}overlapping classes",
					if ok { "no " } else { "" }
				),
			};
			if ok {
				let _ = write!(sb, "\"Ok\": \"{}\"", descr);
			} else {
				let _ = write!(sb, "\"Fail\": \"{}\"", descr);
			}
			let _ = write!(sb, ", \"Code\": \"{}\"}}", CRITERIAS[i]);
			if i < CRITERIAS.len() - 1 {
				sb.push_str(", ");
			}
		}
		sb.push(']');

		let room_schedule = time_table
			.entry(key)
			.or_insert_with(|| vec![None; ROOM_COLUMN_NUMBER]);
		room_schedule[day] = Some(sb);
		ci += CRITERIAS.len();
	}

	time_table
}

fn get_cell(content: Option<&str>, duration: i32) -> String {
	if duration == 0 {
		return "{}".to_string();
	}
	let Some(text) = content else {
		return "{}".to_string();
	};
	format!("{{{}, \"Duration\": {}}}", text, duration)
}

pub fn get_result(solution: &Schedule) -> String {
	let config = solution.configuration();
	let nr = config.number_of_rooms();
	let mut slot_table = SlotTable::new();
	let time_table = generate_time_table(solution, &mut slot_table);
	if slot_table.is_empty() || time_table.is_empty() {
		return String::new();
	}

	let mut sb = String::new();
	for k in 0..nr {
		let Some(room) = config.get_room_by_id(k) else {
			continue;
		};
		for j in 0..ROOM_ROW_NUMBER {
			if j == 0 {
				if k > 0 {
					sb.push_str(", ");
				}
				sb.push_str(&get_room_json(room));
			} else {
				let key = (j, k);
				let room_duration = slot_table.get(&key);
				let room_schedule = time_table.get(&key);
				let _ = write!(sb, "\"Room {} ({})\": {{", room.id, PERIODS[j]);
				for i in 1..ROOM_COLUMN_NUMBER {
					if room_schedule.is_none() && room_duration.is_none() {
						continue;
					}
					let content = room_schedule.and_then(|rs| rs[i].as_deref());
					let dur = room_duration.map_or(0, |rd| rd[i]);
					let _ = write!(sb, "\"{}\": {}", WEEK_DAYS[i - 1], get_cell(content, dur));
					if i < ROOM_COLUMN_NUMBER - 1 {
						sb.push_str(", ");
					}
				}
				sb.push('}');
			}
			if j < ROOM_ROW_NUMBER - 1 {
				sb.push_str(", ");
			}
		}
	}

	format!("{{{}}}", sb)
}
