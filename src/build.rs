fn main() {
	if std::env::var("CARGO_CFG_WINDOWS").is_ok() {
		let mut res = winres::WindowsResource::new();
		res.set("ProductVersion", env!("CARGO_PKG_VERSION"))
			.set("CompanyName", "Miller Cy Chan")
			.set("FileDescription", "Making a Class Schedule Using a Genetic Algorithm with Python.")
			.set("InternalName", "ga_schedule_rs.exe")
			.set("LegalCopyright", "Copyright © 2022 - 2024")
			.set("OriginalFilename", "ga_schedule_rs.exe")
			.set("ProductName", "ga_schedule_rs")
			.compile()
			.unwrap();
	}
}
