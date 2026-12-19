use crate::model::configuration::Configuration;
use crate::model::constant::{DAYS_NUM, DAY_HOURS};
use crate::model::course_class::CourseClass;
use crate::model::reservation::Reservation;
use crate::model::room::Room;
use crate::model::schedule::Schedule;
use std::collections::HashMap;
use std::fmt::Write as _;

const ROOM_COLUMN_NUMBER: usize = DAYS_NUM + 1;
const ROOM_ROW_NUMBER: usize = DAY_HOURS + 1;

const COLOR1: &str = "#319378";
const COLOR2: &str = "#CE0000";
const CRITERIAS: [char; 5] = ['R', 'S', 'L', 'P', 'G'];
const OK_DESCR: [&str; 5] = [
	"Current room has no overlapping",
	"Current room has enough seats",
	"Current room with enough computers if they are required",
	"Professors have no overlapping classes",
	"Student groups has no overlapping classes",
];
const FAIL_DESCR: [&str; 5] = [
	"Current room has overlapping",
	"Current room has not enough seats",
	"Current room with not enough computers if they are required",
	"Professors have overlapping classes",
	"Student groups have overlapping classes",
];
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

fn get_table_header(room: &Room) -> String {
	let mut sb = String::new();
	let _ = write!(
		sb,
		"<tr><th style='border: .1em solid black' scope='col' colspan='2'>Room: {}</th>\n",
		room.name
	);
	for week_day in WEEK_DAYS {
		let _ = write!(
			sb,
			"<th style='border: .1em solid black; padding: .25em; width: 15%' scope='col' rowspan='2'>{}</th>\n",
			week_day
		);
	}
	sb.push_str("</tr>\n<tr>\n");
	let _ = write!(
		sb,
		"<th style='border: .1em solid black; padding: .25em'>Lab: {}</th>\n",
		if room.lab { "Yes" } else { "No" }
	);
	let _ = write!(
		sb,
		"<th style='border: .1em solid black; padding: .25em'>Seats: {}</th>\n",
		room.number_of_seats
	);
	sb.push_str("</tr>\n");
	sb
}

fn get_course_class(
	config: &Configuration,
	cc: &CourseClass,
	criterias: &[bool],
	ci: usize,
) -> String {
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
		"{}<br />{}<br />{}<br />",
		course_name,
		prof_name,
		groups.join("/")
	);
	if cc.lab_required {
		sb.push_str("Lab<br />");
	}
	for i in 0..CRITERIAS.len() {
		if criterias[ci + i] {
			let _ = write!(
				sb,
				"<span style='color:{}' title='{}'> {} </span>",
				COLOR1, OK_DESCR[i], CRITERIAS[i]
			);
		} else {
			let _ = write!(
				sb,
				"<span style='color:{}' title='{}'> {} </span>",
				COLOR2, FAIL_DESCR[i], CRITERIAS[i]
			);
		}
	}
	sb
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
		let day_id = res.day + 1;
		let period_id = res.time + 1;
		let room_id = res.room;

		let key = (period_id, room_id);
		let room_durations = slot_table.entry(key).or_insert([0; ROOM_COLUMN_NUMBER]);
		room_durations[day_id] = cc.duration as i32;

		for m in 1..cc.duration {
			let next_row = (period_id + m, room_id);
			let next_dur = slot_table.entry(next_row).or_insert([0; ROOM_COLUMN_NUMBER]);
			if next_dur[day_id] < 1 {
				next_dur[day_id] = -1;
			}
		}

		let room_schedule = time_table
			.entry(key)
			.or_insert_with(|| vec![None; ROOM_COLUMN_NUMBER]);
		room_schedule[day_id] = Some(get_course_class(config, cc, solution.criteria(), ci));
		ci += CRITERIAS.len();
	}

	time_table
}

fn get_html_cell(content: Option<&str>, rowspan: i32) -> String {
	if rowspan == 0 {
		return "<td></td>".to_string();
	}
	let Some(text) = content else {
		return String::new();
	};
	if rowspan > 1 {
		format!(
			"<td style='border: .1em solid black; padding: .25em' rowspan='{}'>{}</td>",
			rowspan, text
		)
	} else {
		format!(
			"<td style='border: .1em solid black; padding: .25em'>{}</td>",
			text
		)
	}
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
	for room_id in 0..nr {
		let Some(room) = config.get_room_by_id(room_id) else {
			continue;
		};
		for period_id in 0..ROOM_ROW_NUMBER {
			if period_id == 0 {
				let _ = write!(
					sb,
					"<div id='room_{}' style='padding: 0.5em'>\n<table style='border-collapse: collapse; width: 95%'>\n{}",
					room.name,
					get_table_header(room)
				);
			} else {
				let key = (period_id, room_id);
				let room_durations = slot_table.get(&key);
				let room_schedule = time_table.get(&key);
				sb.push_str("<tr>");
				for day_id in 0..ROOM_COLUMN_NUMBER {
					if day_id == 0 {
						let _ = write!(
							sb,
							"<th style='border: .1em solid black; padding: .25em' scope='row' colspan='2'>{}</th>\n",
							PERIODS[period_id]
						);
						continue;
					}
					if room_schedule.is_none() && room_durations.is_none() {
						continue;
					}
					let content = room_schedule.and_then(|rs| rs[day_id].as_deref());
					let rowspan = room_durations.map_or(0, |rd| rd[day_id]);
					sb.push_str(&get_html_cell(content, rowspan));
				}
				sb.push_str("</tr>\n");
			}
			if period_id == ROOM_ROW_NUMBER - 1 {
				sb.push_str("</table>\n</div>\n");
			}
		}
	}
	sb
}
