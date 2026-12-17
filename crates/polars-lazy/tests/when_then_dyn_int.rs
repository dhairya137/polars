#![cfg(all(feature = "streaming", feature = "dtype-i8", feature = "dtype-i128"))]

use polars_core::df;
use polars_core::prelude::*;
use polars_lazy::prelude::*;
use polars_plan::plans::{DynLiteralValue, LiteralValue};

fn dyn_int(v: i128) -> Expr {
    Expr::Literal(LiteralValue::Dyn(DynLiteralValue::Int(v)))
}

#[test]
fn test_when_then_dyn_int_different_sizes_31665() -> PolarsResult<()> {
    let e = when(col("x").eq(dyn_int(1)))
        .then(dyn_int(1))
        .otherwise(dyn_int(1_i128 << 40));

    for engine in [Engine::InMemory, Engine::Streaming] {
        // Both branches taken.
        let lf = df!["x" => [1_i64, 2]]?.lazy().select([e.clone()]);
        let schema = lf.clone().collect_schema()?;
        assert_eq!(schema.get("literal"), Some(&DataType::Int64));
        let out = lf.collect_with_engine(engine)?.unwrap_single();
        assert_eq!(out.column("literal")?.dtype(), &DataType::Int64);
        assert_eq!(out, df!["literal" => [1_i64, 1_i64 << 40]]?);

        // Only truthy branch taken (previously returned Int32).
        let lf = df!["x" => [1_i64]]?.lazy().select([e.clone()]);
        let out = lf.collect_with_engine(engine)?.unwrap_single();
        assert_eq!(out.column("literal")?.dtype(), &DataType::Int64);
        assert_eq!(out, df!["literal" => [1_i64]]?);

        // Only falsy branch taken.
        let lf = df!["x" => [2_i64]]?.lazy().select([e.clone()]);
        let out = lf.collect_with_engine(engine)?.unwrap_single();
        assert_eq!(out.column("literal")?.dtype(), &DataType::Int64);
        assert_eq!(out, df!["literal" => [1_i64 << 40]]?);

        // Empty input.
        let lf = df!["x" => Vec::<i64>::new()]?.lazy().select([e.clone()]);
        let out = lf.collect_with_engine(engine)?.unwrap_single();
        assert_eq!(out.column("literal")?.dtype(), &DataType::Int64);
        assert_eq!(out.height(), 0);

        // Multi-chunk input so streaming processes each branch in a separate morsel.
        let mut chunked = df!["x" => [1_i64]]?;
        chunked.vstack_mut(&df!["x" => [2_i64]]?)?;
        let out = chunked
            .lazy()
            .select([e.clone()])
            .collect_with_engine(engine)?
            .unwrap_single();
        assert_eq!(out.column("literal")?.dtype(), &DataType::Int64);
        assert_eq!(out, df!["literal" => [1_i64, 1_i64 << 40]]?);
    }

    Ok(())
}

#[test]
fn test_when_then_dyn_int_u64_and_i128() -> PolarsResult<()> {
    let big_u64: i128 = 1_i128 << 63;

    // Positive small int + u64-sized int -> UInt64 across both branches and single branch.
    let e_u64 = when(col("x").eq(dyn_int(1)))
        .then(dyn_int(1))
        .otherwise(dyn_int(big_u64));
    for engine in [Engine::InMemory, Engine::Streaming] {
        let lf = df!["x" => [1_i64, 2]]?.lazy().select([e_u64.clone()]);
        assert_eq!(
            lf.clone().collect_schema()?.get("literal"),
            Some(&DataType::UInt64)
        );
        let out = lf.collect_with_engine(engine)?.unwrap_single();
        assert_eq!(out.column("literal")?.dtype(), &DataType::UInt64);
        assert_eq!(out, df!["literal" => [1_u64, big_u64 as u64]]?);

        let lf_one = df!["x" => [1_i64]]?.lazy().select([e_u64.clone()]);
        let out_one = lf_one.collect_with_engine(engine)?.unwrap_single();
        assert_eq!(out_one.column("literal")?.dtype(), &DataType::UInt64);
        assert_eq!(out_one, df!["literal" => [1_u64]]?);
    }

    // Negative small int + u64-sized int -> Int128.
    let e_i128 = when(col("x").eq(dyn_int(1)))
        .then(dyn_int(-1))
        .otherwise(dyn_int(big_u64));
    for engine in [Engine::InMemory, Engine::Streaming] {
        let lf = df!["x" => [1_i64, 2]]?.lazy().select([e_i128.clone()]);
        assert_eq!(
            lf.clone().collect_schema()?.get("literal"),
            Some(&DataType::Int128)
        );
        let out = lf.collect_with_engine(engine)?.unwrap_single();
        assert_eq!(out.column("literal")?.dtype(), &DataType::Int128);
        assert_eq!(out, df!["literal" => [-1_i128, big_u64]]?);
    }

    Ok(())
}

#[test]
fn test_when_then_chained_dyn_int_and_narrow_binary_coercion() -> PolarsResult<()> {
    // Chained when/then/when/then/otherwise.
    let chained = when(col("x").eq(dyn_int(1)))
        .then(dyn_int(1))
        .when(col("x").eq(dyn_int(2)))
        .then(dyn_int(2))
        .otherwise(dyn_int(1_i128 << 40));

    for engine in [Engine::InMemory, Engine::Streaming] {
        for xs in [vec![1_i64, 2, 3], vec![1], vec![2], vec![3]] {
            let expected: Vec<i64> = xs
                .iter()
                .map(|&v| match v {
                    1 => 1,
                    2 => 2,
                    _ => 1_i64 << 40,
                })
                .collect();
            let lf = df!["x" => xs]?.lazy().select([chained.clone()]);
            let out = lf.collect_with_engine(engine)?.unwrap_single();
            assert_eq!(out.column("literal")?.dtype(), &DataType::Int64);
            assert_eq!(out, df!["literal" => expected]?);
        }
    }

    // Outer binary expression with Int8 must still coerce dynamic int ternary to Int8.
    let narrow = when(col("x").eq(dyn_int(1)))
        .then(dyn_int(1))
        .otherwise(dyn_int(2))
        + col("y");
    for engine in [Engine::InMemory, Engine::Streaming] {
        let lf = df!["x" => [1_i64, 2], "y" => [10_i8, 20]]?
            .lazy()
            .select([narrow.clone()]);
        assert_eq!(
            lf.clone().collect_schema()?.get("literal"),
            Some(&DataType::Int8)
        );
        let out = lf.collect_with_engine(engine)?.unwrap_single();
        assert_eq!(out.column("literal")?.dtype(), &DataType::Int8);
        assert_eq!(out, df!["literal" => [11_i8, 22]]?);
    }

    Ok(())
}

#[test]
fn test_when_then_dyn_int_group_by_31665() -> PolarsResult<()> {
    let big_u64: i128 = 1_i128 << 63;

    // Group-by aggregation with dynamic ints whose supertype is Int64 or UInt64.
    for (rhs, expected_inner) in [(1_i128 << 40, DataType::Int64), (big_u64, DataType::UInt64)] {
        let e_list = when(col("x").eq(dyn_int(1)))
            .then(dyn_int(1))
            .otherwise(dyn_int(rhs));
        let e_scalar = when(col("x").sum().eq(dyn_int(1)))
            .then(dyn_int(1))
            .otherwise(dyn_int(rhs));

        for engine in [Engine::InMemory, Engine::Streaming] {
            let lf = df!["g" => [1_i64, 1, 2], "x" => [1_i64, 2, 1]]?
                .lazy()
                .group_by([col("g")])
                .agg([e_list.clone().alias("a"), e_scalar.clone().alias("b")]);
            let schema = lf.clone().collect_schema()?;
            assert_eq!(
                schema.get("a"),
                Some(&DataType::List(Box::new(expected_inner.clone())))
            );
            assert_eq!(schema.get("b"), Some(&expected_inner));

            let out = lf.collect_with_engine(engine)?.unwrap_single();
            assert_eq!(
                out.column("a")?.dtype(),
                &DataType::List(Box::new(expected_inner.clone()))
            );
            assert_eq!(out.column("b")?.dtype(), &expected_inner);
        }
    }

    Ok(())
}
