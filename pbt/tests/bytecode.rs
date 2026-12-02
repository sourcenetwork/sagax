// Expected behaviour: master plan 2.5 & 6.1 (every lowered plan passes BytecodeVerifier;
// mangled bytecode is either cleanly rejected by decode/verify or remains safe).

use ephyra::{Config, Source};
use sagax::{BytecodeProgram, BytecodeVerifier, PlanLowerer, StandardDialect};
use sagax_pbt::{check_source, gen_filter_plan, mangle, sample_catalog};

#[test]
fn prop_bytecode_verifier_and_mangled_rejection() {
    let cat = sample_catalog(1);
    let dialect = StandardDialect::new();

    check_source(&Config::default().tests(150), |g: &mut Source| {
        let (plan, _) = gen_filter_plan(g);
        let prog = PlanLowerer::lower(&plan, &cat, &dialect).map_err(|e| e.to_string())?;
        BytecodeVerifier::verify(&prog).map_err(|e| e.to_string())?;

        let mut bytes = Vec::new();
        prog.encode(&mut bytes).map_err(|e| e.to_string())?;
        let decoded = BytecodeProgram::decode(&bytes).map_err(|e| e.to_string())?;
        if decoded != prog {
            return Err("bytecode decode mismatch".to_owned());
        }

        let mangled = mangle(&bytes, g);
        if let Ok(bad_prog) = BytecodeProgram::decode(&mangled) {
            let _ = BytecodeVerifier::verify(&bad_prog);
        }
        Ok(())
    })
    .assert_passed();
}
