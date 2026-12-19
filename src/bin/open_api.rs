use ga_schedule_rs::ga::amga2::Amga2;
use ga_schedule_rs::html_output;
use ga_schedule_rs::json_output;
use ga_schedule_rs::model::configuration::Configuration;
use ga_schedule_rs::model::schedule::Schedule;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::Arc;

fn handle_client(mut stream: TcpStream) {
	let mut reader = BufReader::new(match stream.try_clone() {
		Ok(s) => s,
		Err(_) => return,
	});

	let mut request_line = String::new();
	if reader.read_line(&mut request_line).is_err() {
		return;
	}
	let path = request_line
		.split_whitespace()
		.nth(1)
		.unwrap_or("/")
		.to_string();

	let mut content_length = 0_usize;
	loop {
		let mut line = String::new();
		if reader.read_line(&mut line).is_err() || line.trim().is_empty() {
			break;
		}
		if let Some((name, val)) = line.split_once(':') {
			if name.trim().eq_ignore_ascii_case("content-length") {
				content_length = val.trim().parse().unwrap_or(0);
			}
		}
	}

	let mut body = vec![0_u8; content_length];
	if content_length > 0 && reader.read_exact(&mut body).is_err() {
		return;
	}
	let body_str = String::from_utf8_lossy(&body);

	let mut configuration = Configuration::new();
	let (status, content_type, resp_body) = match configuration.parse(&body_str) {
		Ok(()) => {
			let prototype = Schedule::new(Arc::new(configuration));
			let mut alg = Amga2::new(prototype.clone(), 0.35, 2, 80.0, 3.0);
			println!("\n\nGaSchedule Version 1.2.0 . Making a Class Schedule Using {}.", alg);
			println!("Copyright (C) 2022 Miller Cy Chan.");
			alg.run(9999, 0.999);
			let result = alg.result().cloned().unwrap_or(prototype);

			if path.ends_with("html") {
				("200 OK", "text/html; charset=utf-8", html_output::get_result(&result))
			} else if path.ends_with("json") {
				("200 OK", "application/json; charset=utf-8", json_output::get_result(&result))
			} else {
				("200 OK", "text/plain; charset=utf-8", String::new())
			}
		}
		Err(err) => ("503 Service Unavailable", "text/plain; charset=utf-8", err),
	};

	let response = format!(
		"HTTP/1.1 {}\r\nAccess-Control-Allow-Origin: *\r\nContent-Type: {}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
		status,
		content_type,
		resp_body.len(),
		resp_body
	);
	let _ = stream.write_all(response.as_bytes());
	let _ = stream.flush();
}

fn main() {
	let listener = TcpListener::bind("127.0.0.1:1953").expect("bind 127.0.0.1:1953");
	println!("OpenApi listening on http://127.0.0.1:1953");
	for stream in listener.incoming().flatten() {
		std::thread::spawn(|| handle_client(stream));
	}
}
