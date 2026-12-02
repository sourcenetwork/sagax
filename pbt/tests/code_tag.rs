// Expected behaviour: master plan 2.2 & 6.1 (CodeTag matches only when every single field
// equals the running process's; mutating any field yields a mismatch).

use ephyra::{Config, Source};
use sagax::CodeTag;
use sagax_pbt::check_source;

#[test]
fn prop_code_tag_sensitive_to_every_field() {
    check_source(&Config::default().tests(150), |g: &mut Source| {
        let base = CodeTag::current("opt=speed", "x86_64-unknown-linux-gnu", "avx2");
        let mut bytes = Vec::new();
        base.encode(&mut bytes);
        let (decoded, used) = CodeTag::decode(&bytes).map_err(|e| e.to_string())?;
        if used != bytes.len() || !decoded.matches(&base) {
            return Err("exact CodeTag failed roundtrip".to_owned());
        }

        let field = g.index(7);
        let mut mutated = base.clone();
        match field {
            0 => mutated.helper_table_digest.0[0] ^= 1,
            1 => mutated.codegen_epoch = mutated.codegen_epoch.wrapping_add(1),
            2 => mutated.cranelift_version.push('x'),
            3 => mutated.cranelift_settings.push('x'),
            4 => mutated.target_triple.push('x'),
            5 => mutated.cpu_features.push('x'),
            _ => mutated.page_size = mutated.page_size.wrapping_add(4096),
        }
        if mutated.matches(&base) {
            return Err(format!("CodeTag accepted mutation of field {field}"));
        }
        Ok(())
    })
    .assert_passed();
}
