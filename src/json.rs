#[derive(Clone, Debug, PartialEq)]
pub enum JsonValue {
	Null,
	Bool(bool),
	Number(f64),
	String(String),
	Array(Vec<JsonValue>),
	Object(Vec<(String, JsonValue)>),
}

impl JsonValue {
	pub fn as_object(&self) -> Option<&[(String, JsonValue)]> {
		match self {
			JsonValue::Object(entries) => Some(entries),
			_ => None,
		}
	}

	pub fn as_array(&self) -> Option<&[JsonValue]> {
		match self {
			JsonValue::Array(items) => Some(items),
			_ => None,
		}
	}

	pub fn as_str(&self) -> Option<&str> {
		match self {
			JsonValue::String(s) => Some(s),
			_ => None,
		}
	}

	pub fn as_bool(&self) -> Option<bool> {
		match self {
			JsonValue::Bool(b) => Some(*b),
			_ => None,
		}
	}

	pub fn as_i64(&self) -> Option<i64> {
		match self {
			JsonValue::Number(n) => Some(*n as i64),
			_ => None,
		}
	}

	pub fn get(&self, key: &str) -> Option<&JsonValue> {
		self.as_object()?
			.iter()
			.find(|(k, _)| k == key)
			.map(|(_, v)| v)
	}
}

pub fn escape_json(s: &str) -> String {
	let mut out = String::with_capacity(s.len());
	for ch in s.chars() {
		match ch {
			'"' => out.push_str("\\\""),
			'\\' => out.push_str("\\\\"),
			'\x08' => out.push_str("\\b"),
			'\x0c' => out.push_str("\\f"),
			'\n' => out.push_str("\\n"),
			'\r' => out.push_str("\\r"),
			'\t' => out.push_str("\\t"),
			c if (c as u32) < 0x20 => {
				out.push_str(&format!("\\u{:04x}", c as u32));
			}
			c => out.push(c),
		}
	}
	out
}

pub fn parse_json(input: &str) -> Result<JsonValue, String> {
	let mut parser = Parser {
		bytes: input.as_bytes(),
		pos: 0,
	};
	let val = parser.parse_value()?;
	parser.skip_ws();
	if parser.pos != parser.bytes.len() {
		return Err(format!("Trailing characters at byte {}", parser.pos));
	}
	Ok(val)
}

struct Parser<'a> {
	bytes: &'a [u8],
	pos: usize,
}

impl<'a> Parser<'a> {
	fn skip_ws(&mut self) {
		while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_whitespace() {
			self.pos += 1;
		}
	}

	fn peek(&self) -> Option<u8> {
		self.bytes.get(self.pos).copied()
	}

	fn next_byte(&mut self) -> Result<u8, String> {
		let b = self
			.peek()
			.ok_or_else(|| format!("Unexpected end of input at {}", self.pos))?;
		self.pos += 1;
		Ok(b)
	}

	fn parse_value(&mut self) -> Result<JsonValue, String> {
		self.skip_ws();
		match self.peek() {
			Some(b'{') => self.parse_object(),
			Some(b'[') => self.parse_array(),
			Some(b'"') => self.parse_string().map(JsonValue::String),
			Some(b't') => self.expect_bytes(b"true", JsonValue::Bool(true)),
			Some(b'f') => self.expect_bytes(b"false", JsonValue::Bool(false)),
			Some(b'n') => self.expect_bytes(b"null", JsonValue::Null),
			Some(b'-' | b'0'..=b'9') => self.parse_number(),
			Some(b) => Err(format!("Unexpected byte '{}' at {}", b as char, self.pos)),
			None => Err("Unexpected end of JSON input".to_string()),
		}
	}

	fn expect_bytes(&mut self, expected: &[u8], val: JsonValue) -> Result<JsonValue, String> {
		if self.bytes[self.pos..].starts_with(expected) {
			self.pos += expected.len();
			Ok(val)
		} else {
			Err(format!("Invalid literal at byte {}", self.pos))
		}
	}

	fn parse_object(&mut self) -> Result<JsonValue, String> {
		self.pos += 1;
		self.skip_ws();
		let mut entries = Vec::new();
		if self.peek() == Some(b'}') {
			self.pos += 1;
			return Ok(JsonValue::Object(entries));
		}
		loop {
			self.skip_ws();
			let key = self.parse_string()?;
			self.skip_ws();
			if self.next_byte()? != b':' {
				return Err(format!("Expected ':' at byte {}", self.pos));
			}
			let val = self.parse_value()?;
			entries.push((key, val));
			self.skip_ws();
			match self.next_byte()? {
				b',' => continue,
				b'}' => break,
				other => return Err(format!("Expected ',' or '}}' got '{}'", other as char)),
			}
		}
		Ok(JsonValue::Object(entries))
	}

	fn parse_array(&mut self) -> Result<JsonValue, String> {
		self.pos += 1;
		self.skip_ws();
		let mut items = Vec::new();
		if self.peek() == Some(b']') {
			self.pos += 1;
			return Ok(JsonValue::Array(items));
		}
		loop {
			items.push(self.parse_value()?);
			self.skip_ws();
			match self.next_byte()? {
				b',' => continue,
				b']' => break,
				other => return Err(format!("Expected ',' or ']' got '{}'", other as char)),
			}
		}
		Ok(JsonValue::Array(items))
	}
}

impl<'a> Parser<'a> {
	fn parse_string(&mut self) -> Result<String, String> {
		if self.next_byte()? != b'"' {
			return Err(format!("Expected '\"' at byte {}", self.pos));
		}
		let mut out = String::new();
		loop {
			let b = self.next_byte()?;
			match b {
				b'"' => return Ok(out),
				b'\\' => {
					let esc = self.next_byte()?;
					match esc {
						b'"' => out.push('"'),
						b'\\' => out.push('\\'),
						b'/' => out.push('/'),
						b'b' => out.push('\x08'),
						b'f' => out.push('\x0c'),
						b'n' => out.push('\n'),
						b'r' => out.push('\r'),
						b't' => out.push('\t'),
						b'u' => {
							let code = self.parse_hex4()?;
							let ch = char::from_u32(code)
								.ok_or_else(|| format!("Invalid unicode escape \\u{:04x}", code))?;
							out.push(ch);
						}
						other => return Err(format!("Invalid escape '\\{}'", other as char)),
					}
				}
				c if c < 0x80 => out.push(c as char),
				first => {
					self.pos -= 1;
					let rest = std::str::from_utf8(&self.bytes[self.pos..])
						.map_err(|e| format!("Invalid UTF-8 in string: {e}"))?;
					let ch = rest.chars().next().ok_or("Empty UTF-8 char")?;
					let _ = first;
					out.push(ch);
					self.pos += ch.len_utf8();
				}
			}
		}
	}

	fn parse_hex4(&mut self) -> Result<u32, String> {
		let mut val = 0_u32;
		for _ in 0..4 {
			let b = self.next_byte()?;
			let digit = match b {
				b'0'..=b'9' => (b - b'0') as u32,
				b'a'..=b'f' => (b - b'a' + 10) as u32,
				b'A'..=b'F' => (b - b'A' + 10) as u32,
				_ => return Err(format!("Invalid hex digit '{}'", b as char)),
			};
			val = (val << 4) | digit;
		}
		Ok(val)
	}

	fn parse_number(&mut self) -> Result<JsonValue, String> {
		let start = self.pos;
		if self.peek() == Some(b'-') {
			self.pos += 1;
		}
		while matches!(self.peek(), Some(b'0'..=b'9')) {
			self.pos += 1;
		}
		if self.peek() == Some(b'.') {
			self.pos += 1;
			while matches!(self.peek(), Some(b'0'..=b'9')) {
				self.pos += 1;
			}
		}
		if matches!(self.peek(), Some(b'e' | b'E')) {
			self.pos += 1;
			if matches!(self.peek(), Some(b'+' | b'-')) {
				self.pos += 1;
			}
			while matches!(self.peek(), Some(b'0'..=b'9')) {
				self.pos += 1;
			}
		}
		let slice = std::str::from_utf8(&self.bytes[start..self.pos])
			.map_err(|e| format!("Invalid number UTF-8: {e}"))?;
		let num: f64 = slice
			.parse()
			.map_err(|e| format!("Invalid number '{slice}': {e}"))?;
		Ok(JsonValue::Number(num))
	}
}
