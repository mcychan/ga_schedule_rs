use ga_schedule_rs::ga::amga2::Amga2;
use ga_schedule_rs::ga::ap_nsga_iii::ApNsgaIII;
use ga_schedule_rs::ga::chromosome::Chromosome;
use ga_schedule_rs::ga::cso::Cso;
use ga_schedule_rs::ga::dlba::Dlba;
use ga_schedule_rs::ga::fpa::Fpa;
use ga_schedule_rs::ga::ga_qpso::GaQpso;
use ga_schedule_rs::ga::genetic_algorithm::GeneticAlgorithm;
use ga_schedule_rs::ga::ngra::Ngra;
use ga_schedule_rs::ga::nsga_ii::NsgaII;
use ga_schedule_rs::ga::nsga_iii::NsgaIII;
use ga_schedule_rs::html_output;
use ga_schedule_rs::json::parse_json;
use ga_schedule_rs::json_output;
use ga_schedule_rs::model::configuration::Configuration;
use ga_schedule_rs::model::schedule::Schedule;
use rand::{rngs::StdRng, SeedableRng};
use std::path::Path;
use std::sync::Arc;

fn load_sample_config() -> Arc<Configuration> {
	let mut cfg = Configuration::new();
	cfg.parse_file(Path::new("GaSchedule.json"))
		.expect("parse GaSchedule.json");
	Arc::new(cfg)
}

#[test]
fn test_configuration_parsing() {
	let cfg = load_sample_config();
	assert!(!cfg.is_empty());
	assert_eq!(cfg.number_of_professors(), 13);
	assert_eq!(cfg.number_of_courses(), 8);
	assert_eq!(cfg.number_of_rooms(), 2);
	assert_eq!(cfg.number_of_student_groups(), 4);
	assert_eq!(cfg.number_of_course_classes(), 27);
}

#[test]
fn test_schedule_operators_and_outputs() {
	let cfg = load_sample_config();
	let proto = Schedule::new(cfg);
	let mut rng = StdRng::seed_from_u64(42);
	let p1 = proto.make_child_from_prototype(&mut rng);
	let p2 = proto.make_child_from_prototype(&mut rng);

	assert!(p1.fitness() > 0.0 && p1.fitness() <= 1.0);
	let mut child = p1.crossover(&p2, 2, 100.0, &mut rng);
	child.mutation(2, 100.0, &mut rng);
	assert!(child.fitness() > 0.0 && child.fitness() <= 1.0);

	let html = html_output::get_result(&child);
	assert!(html.contains("Room: R3"));
	assert!(html.contains("Room: R7"));

	let json_str = json_output::get_result(&child);
	let parsed = parse_json(&json_str).expect("valid JSON output");
	assert!(parsed.get("Room 0").is_some());
	assert!(parsed.get("Room 1").is_some());
}

#[test]
fn test_cso_solves_sample_schedule() {
	let cfg = load_sample_config();
	let proto = Schedule::new(cfg);
	let mut alg = Cso::new(proto, 2, 2, 80.0, 3.0);
	alg.run(9999, 0.999);
	let best = alg.result();
	assert!(best.fitness() > 0.999, "CSO fitness was {}", best.fitness());
}

#[test]
fn test_all_algorithms_execute() {
	let cfg = load_sample_config();
	let proto = Schedule::new(cfg);

	let mut ga = GeneticAlgorithm::new(proto.clone(), 2, 2, 80.0, 3.0);
	ga.run(500, 0.999);
	assert!(ga.result().fitness() > 0.8);

	let mut nsga2 = NsgaII::new(proto.clone(), 2, 2, 80.0, 3.0);
	nsga2.run(200, 0.999);
	assert!(nsga2.result().unwrap().fitness() > 0.7);

	let mut ngra = Ngra::new(proto.clone(), 2, 2, 80.0, 3.0);
	ngra.run(200, 0.999);
	assert!(ngra.result().unwrap().fitness() > 0.7);

	let mut nsga3 = NsgaIII::new(proto.clone(), 2, 2, 80.0, 3.0);
	nsga3.run(200, 0.999);
	assert!(nsga3.result().fitness() > 0.7);

	let mut ap = ApNsgaIII::new(proto.clone(), 2, 2, 80.0, 3.0);
	ap.run(200, 0.999);
	assert!(ap.result().fitness() > 0.7);

	let mut amga2 = Amga2::new(proto.clone(), 0.35, 2, 80.0, 3.0);
	amga2.run(200, 0.999);
	assert!(amga2.result().unwrap().fitness() > 0.7);

	let mut dlba = Dlba::new(proto.clone(), 2, 2, 80.0, 3.0);
	dlba.run(200, 0.999);
	assert!(dlba.result().fitness() > 0.7);

	let mut fpa = Fpa::new(proto.clone(), 2, 2, 80.0, 3.0);
	fpa.run(200, 0.999);
	assert!(fpa.result().fitness() > 0.7);

	let mut qpso = GaQpso::new(proto, 2, 2, 80.0, 3.0);
	qpso.run(200, 0.999);
	assert!(qpso.result().fitness() > 0.7);
}
