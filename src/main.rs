use ga_schedule_rs::ga::factory::{create_algorithm, Algorithm};
use ga_schedule_rs::html_output;
use ga_schedule_rs::model::configuration::Configuration;
use ga_schedule_rs::model::schedule::Schedule;
use std::env;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::time::Instant;

fn open_file(path: &Path) -> io::Result<()> {
	#[cfg(target_os = "windows")]
	{
		Command::new("cmd")
			.args(["/C", "start", ""])
			.arg(path)
			.spawn()?;
	}

	#[cfg(target_os = "macos")]
	{
		Command::new("open").arg(path).spawn()?;
	}

	#[cfg(all(unix, not(target_os = "macos")))]
	{
		Command::new("xdg-open").arg(path).spawn()?;
	}

	Ok(())
}

fn resolve_input_file(file_name: &str) -> PathBuf {
	let p = PathBuf::from(file_name);
	if p.exists() {
		return p;
	}
	let src_fallback = Path::new("src").join(file_name);
	if src_fallback.exists() {
		return src_fallback;
	}
	p
}

fn execute_algorithm(
	alg: &mut dyn Algorithm<Schedule>,
	max_repeat: usize,
	min_fitness: f32,
) -> (String, Schedule) {
	let label = alg.to_string();
	alg.run(max_repeat, min_fitness);
	let result = alg.result_chromosome();
	(label, result)
}

fn run_algorithm(
	alg_name: &str,
	prototype: &Schedule,
) -> (String, Schedule) {
	let mut alg: Box<dyn Algorithm<Schedule>> = create_algorithm(alg_name, prototype);
	execute_algorithm(alg.as_mut(), 9999, 0.999)
}

fn main() {
	let args: Vec<String> = env::args().skip(1).collect();
	let mut file_name = "GaSchedule.json".to_string();
	let mut alg_name = "cso".to_string();

	let mut i = 0;
	while i < args.len() {
		if args[i] == "--alg" && i + 1 < args.len() {
			alg_name = args[i + 1].clone();
			i += 2;
		} else {
			file_name = args[i].clone();
			i += 1;
		}
	}

	let start = Instant::now();
	let target_file = resolve_input_file(&file_name);
	let mut configuration = Configuration::new();
	if let Err(err) = configuration.parse_file(&target_file) {
		eprintln!("Error loading {}: {}", target_file.display(), err);
		std::process::exit(1);
	}

	let prototype = Schedule::new(Arc::new(configuration));
	let (_label, result) = run_algorithm(&alg_name, &prototype);

	let html_result = html_output::get_result(&result);
	let out_name = Path::new(&file_name)
		.file_name()
		.and_then(|n| n.to_str())
		.unwrap_or("GaSchedule.json")
		.replace(".json", ".htm");
	let temp_file_path = env::temp_dir().join(out_name);
	if let Err(err) = fs::write(&temp_file_path, html_result) {
		eprintln!("Failed to write HTML output: {}", err);
		std::process::exit(1);
	}

	let secs = start.elapsed().as_secs_f64();
	println!(
		"\nCompleted in {:.6} secs. Output: {}",
		secs,
		temp_file_path.display()
	);
	let _ = open_file(&temp_file_path);
}
