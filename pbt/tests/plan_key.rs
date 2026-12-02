// Expected behaviour: master plan 2.2 & 6.1 (canonical plan encoding is injective,
// decode(encode(plan)) == plan, parameter slots exclude argument values, type checker rejects
// single-edit ill-typed plans).

use ephyra::{Config, Source};
use sagax::{
    BinaryOp, CollectionId, DataType, Expr, FieldId, PlanNode, PlanSpec, StandardDialect,
    TypeChecker, decode_plan, encode_plan,
};
use sagax_pbt::{check_source, gen_filter_plan, mangle, sample_catalog};

#[test]
fn prop_plan_key_roundtrip_injectivity_and_checker() {
    let cat = sample_catalog(1);
    let dialect = StandardDialect::new();

    check_source(&Config::default().tests(150), |g: &mut Source| {
        let (plan, _) = gen_filter_plan(g);
        let mut bytes = Vec::new();
        encode_plan(&plan, &mut bytes).map_err(|e| e.to_string())?;
        let decoded = decode_plan(&bytes).map_err(|e| e.to_string())?;
        if decoded != plan {
            return Err("decode(encode(plan)) != plan".to_owned());
        }
        TypeChecker::check(&plan, &cat, &dialect).map_err(|e| e.to_string())?;

        // Two different query shapes must produce different canonical bytes.
        let mut alt = plan.clone();
        alt.param_types.push(DataType::String);
        let mut alt_bytes = Vec::new();
        encode_plan(&alt, &mut alt_bytes).map_err(|e| e.to_string())?;
        if alt_bytes == bytes {
            return Err("distinct plans shared canonical bytes".to_owned());
        }

        // Single type edit (changing param 0 from Int64 to String) must fail type check.
        let bad = PlanSpec {
            param_types: vec![DataType::String, DataType::Float64, DataType::Bool],
            root: PlanNode::Filter {
                input: Box::new(PlanNode::Scan {
                    collection: CollectionId(1),
                    projection: vec![FieldId(0), FieldId(1)],
                    reverse: false,
                    include_meta: false,
                }),
                predicates: vec![Expr::Binary {
                    op: BinaryOp::Gt,
                    left: Box::new(Expr::Column(1)),
                    right: Box::new(Expr::Param(0)),
                }],
            },
        };
        if TypeChecker::check(&bad, &cat, &dialect).is_ok() {
            return Err("type checker accepted ill-typed plan".to_owned());
        }

        // Mangled bytes either fail decode or roundtrip identically to what they decoded.
        let corrupted = mangle(&bytes, g);
        if let Ok(re_plan) = decode_plan(&corrupted) {
            let mut re_bytes = Vec::new();
            encode_plan(&re_plan, &mut re_bytes).map_err(|e| e.to_string())?;
            if re_bytes != corrupted {
                return Err("non-injective decode".to_owned());
            }
        }
        Ok(())
    })
    .assert_passed();
}
