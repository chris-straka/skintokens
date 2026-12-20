//! A creature made of boxes, through the whole tool.

use skintokens_geom::geom::V3;

use crate::check;
use crate::parts::Body;
use crate::roles::{Anatomy, Kind, Role};
use crate::skeleton::Skeleton;
use crate::solid::tests::cuboid;
use crate::weights;

/// A body along z on four legs, a neck and head up and forward, a tail
/// out behind: +Y up, +Z forward, standing on y = 0. Boxes pushed into
/// each other, as a generated mesh's parts are.
fn box_dog() -> (Vec<V3>, Vec<[u32; 3]>) {
    let boxes: [(V3, V3); 8] = [
        ([-0.15, 0.45, -0.45], [0.15, 0.75, 0.45]),  // body
        ([0.07, 0.0, 0.30], [0.15, 0.50, 0.40]),     // front left leg
        ([-0.15, 0.0, 0.30], [-0.07, 0.50, 0.40]),   // front right leg
        ([0.07, 0.0, -0.40], [0.15, 0.50, -0.30]),   // hind left leg
        ([-0.15, 0.0, -0.40], [-0.07, 0.50, -0.30]), // hind right leg
        ([-0.06, 0.65, 0.40], [0.06, 0.95, 0.52]),   // neck
        ([-0.08, 0.85, 0.48], [0.08, 1.0, 0.75]),    // head
        ([-0.03, 0.62, -0.85], [0.03, 0.68, -0.40]), // tail
    ];
    let (mut v, mut f) = (vec![], vec![]);
    for (lo, hi) in boxes {
        let (bv, bf) = cuboid(lo, hi, v.len() as u32);
        v.extend(bv);
        f.extend(bf);
    }
    (v, f)
}

#[test]
fn a_box_dog_is_four_legged_with_a_head_and_a_tail() {
    let (v, f) = box_dog();
    let body = Body::build(&v, &f, 96);
    let an = Anatomy::read(&body);
    let names: Vec<&str> = an.limbs.iter().map(|l| l.name.as_str()).collect();
    assert_eq!(an.kind, Kind::FourLegged, "{names:?}");
    assert!(!an.upright);
    assert!(an.forward > 0.0);
    for want in [
        "leg_front.L",
        "leg_front.R",
        "leg_hind.L",
        "leg_hind.R",
        "neck",
        "tail",
    ] {
        assert!(names.contains(&want), "no {want} among {names:?}");
    }
    let tail = an.limbs.iter().find(|l| l.role == Role::Tail).unwrap();
    assert!(
        tail.tip()[2] < -0.7,
        "the tail's line ends at its tip: {:?}",
        tail.tip()
    );
    // the spine runs from over the hind legs to the neck
    assert!(
        an.spine.first().unwrap()[2] < -0.2 && an.spine.last().unwrap()[2] > 0.2,
        "{:?}",
        an.spine
    );
}

#[test]
fn its_own_skeleton_passes_the_check_and_one_without_a_tail_does_not() {
    let (v, f) = box_dog();
    let body = Body::build(&v, &f, 96);
    let an = Anatomy::read(&body);
    let sk = Skeleton::fit(&body, &an);
    // every bone inside, both sides alike
    let own = check::check(&body, &an, sk.bones.clone());
    assert_eq!(own.failing, 0, "{}", own.report);
    assert!(own.score > 90.0, "{}", own.report);
    for side in ["leg_front", "leg_hind"] {
        let n = |s: &str| {
            sk.bones
                .iter()
                .filter(|b| b.name.contains(side) && b.name.ends_with(s))
                .count()
        };
        assert_eq!(n(".L"), n(".R"));
        assert!(n(".L") >= 3);
    }
    // a pair of legs hangs from one bone, and each leg ends in a foot whose
    // joint is near the ground (what a gait needs to plant it)
    for stem in ["leg_front", "leg_hind"] {
        let first = |side: &str| {
            sk.bones
                .iter()
                .find(|b| b.name.contains(stem) && b.name.ends_with(side) && b.index == 0)
                .unwrap()
        };
        assert_eq!(first(".L").parent, first(".R").parent, "{stem}");
        let last = sk
            .bones
            .iter()
            .filter(|b| b.name.contains(stem) && b.name.ends_with(".L"))
            .max_by_key(|b| b.index)
            .unwrap();
        assert!(
            last.head[1] < 0.2,
            "{stem}'s foot joint is {} up",
            last.head[1]
        );
    }
    // the same skeleton with the tail's bones taken out
    let tail = an.limbs.iter().position(|l| l.role == Role::Tail).unwrap();
    let keep: Vec<usize> = (0..sk.bones.len())
        .filter(|&b| sk.bones[b].limb != Some(tail))
        .collect();
    let mut cut: Vec<_> = keep.iter().map(|&b| sk.bones[b].clone()).collect();
    for b in cut.iter_mut() {
        b.parent = b.parent.map(|p| keep.iter().position(|&k| k == p).unwrap());
    }
    let v2 = check::check(&body, &an, cut);
    assert!(v2.failing >= 1 && v2.score < own.score);
    assert!(
        v2.report["findings"].to_string().contains("S_NO_CHAIN"),
        "{}",
        v2.report
    );
}

#[test]
fn weights_keep_a_leg_to_itself() {
    let (v, f) = box_dog();
    let body = Body::build(&v, &f, 96);
    let an = Anatomy::read(&body);
    let sk = Skeleton::fit(&body, &an);
    let skin = weights::skin(&body, &sk, &v, &f, weights::BLEND);
    for (i, p) in v.iter().enumerate() {
        let sum: f32 = skin.weights[i].iter().sum();
        assert!((sum - 1.0).abs() < 1e-4);
        // a foot corner of the front left leg: all of it on that leg's bones
        if p[1] == 0.0 && p[0] > 0.0 && p[2] > 0.0 {
            for k in 0..4 {
                if skin.weights[i][k] > 0.01 {
                    let name = &sk.bones[skin.joints[i][k] as usize].name;
                    assert!(
                        name.contains("leg_front") && name.ends_with(".L"),
                        "foot vertex on {name}"
                    );
                }
            }
        }
    }
}

/// A robe to the ground with a head on top: nothing to stand on.
#[test]
fn a_legless_body_has_a_spine_from_the_ground_up() {
    let (mut v, mut f) = cuboid([-0.2, 0.0, -0.15], [0.2, 1.0, 0.15], 0);
    let (v2, f2) = cuboid([-0.07, 0.95, -0.07], [0.07, 1.3, 0.07], 8);
    v.extend(v2);
    f.extend(f2);
    let body = Body::build(&v, &f, 96);
    let an = Anatomy::read(&body);
    assert_eq!(an.kind, Kind::Legless);
    assert!(an.upright);
    let sk = Skeleton::fit(&body, &an);
    let trunk: Vec<_> = sk.bones.iter().filter(|b| b.trunk).collect();
    assert!(trunk.len() >= 3, "{} trunk bones", trunk.len());
    let (lo, hi) = (
        trunk
            .iter()
            .map(|b| b.head[1])
            .fold(f64::INFINITY, f64::min),
        trunk.iter().map(|b| b.tail[1]).fold(0.0, f64::max),
    );
    assert!(lo < 0.35 && hi > 0.7, "the spine runs from {lo} to {hi}");
}

/// A long, low sauropod: legs a tenth of the body's length, so the parts
/// tree's MIN_LENGTH (7% of the longest side) would drop them as bumps.
/// They are parts because the body stands on them, and each keeps a knee
/// and a foot bone.
#[test]
fn a_long_low_body_reads_four_short_legs_each_with_two_bones() {
    // the feet sit a little back of each column, about a cell, as a
    // generated sauropod's do: the old toe rule read that as backwards
    let boxes: [(V3, V3); 12] = [
        ([-0.12, 0.30, -0.75], [0.12, 0.50, 0.75]), // long low body
        ([0.06, 0.0, 0.35], [0.12, 0.32, 0.43]),    // front left leg
        ([-0.12, 0.0, 0.35], [-0.06, 0.32, 0.43]),  // front right leg
        ([0.06, 0.0, -0.60], [0.12, 0.32, -0.52]),  // hind left leg
        ([-0.12, 0.0, -0.60], [-0.06, 0.32, -0.52]), // hind right leg
        ([-0.05, 0.40, 0.75], [0.05, 0.52, 0.95]),  // neck
        ([-0.06, 0.44, 0.93], [0.06, 0.56, 1.10]),  // head
        ([-0.04, 0.34, -1.05], [0.04, 0.42, -0.75]), // tail
        ([0.06, 0.0, 0.235], [0.12, 0.05, 0.43]),   // front L foot drifts back
        ([-0.12, 0.0, 0.235], [-0.06, 0.05, 0.43]), // front R foot drifts back
        ([0.06, 0.0, -0.715], [0.12, 0.05, -0.52]), // hind L foot drifts back
        ([-0.12, 0.0, -0.715], [-0.06, 0.05, -0.52]), // hind R foot drifts back
    ];
    let (mut v, mut f) = (vec![], vec![]);
    for (lo, hi) in boxes {
        let (bv, bf) = cuboid(lo, hi, v.len() as u32);
        v.extend(bv);
        f.extend(bf);
    }
    let body = Body::build(&v, &f, 160);
    let an = Anatomy::read(&body);
    let names: Vec<&str> = an.limbs.iter().map(|l| l.name.as_str()).collect();
    assert_eq!(an.kind, Kind::FourLegged, "{names:?}");
    // the toes of a short leg are a couple of cells deep: their drift is
    // not the body facing backwards
    assert!(an.forward > 0.0, "a long low body facing +Z read backwards");
    let sk = Skeleton::fit(&body, &an);
    for want in ["leg_front.L", "leg_front.R", "leg_hind.L", "leg_hind.R"] {
        let li = an
            .limbs
            .iter()
            .position(|l| l.name == want)
            .unwrap_or_else(|| panic!("no {want} among {names:?}"));
        let bones = sk.bones.iter().filter(|b| b.limb == Some(li)).count();
        assert!(bones >= 2, "{want}: {bones} bones, want a knee and a foot");
    }
}

/// A spider-like low body on long sideways legs, with a short centred head
/// end: its head is under the parts' MIN_LENGTH against the leg span, but
/// holds a head's worth of terminal body mass at the front. The twin bodies
/// below replace that head with a thin spine tip (headless) or a pair of
/// off-centre front blades (limb-only): neither is a head.
fn short_headed_spider(front: &[(V3, V3)]) -> (Vec<V3>, Vec<[u32; 3]>) {
    let mut boxes: Vec<(V3, V3)> = vec![
        ([-0.15, 0.25, -0.45], [0.15, 0.55, 0.25]),  // body
        ([-0.16, 0.16, 0.15], [0.16, 0.62, 0.36]),   // deep front bulge
        ([0.15, 0.0, -0.35], [0.75, 0.30, -0.25]),   // left rear leg
        ([-0.75, 0.0, -0.35], [-0.15, 0.30, -0.25]), // right rear leg
        ([0.15, 0.0, 0.10], [0.75, 0.30, 0.20]),     // left front leg
        ([-0.75, 0.0, 0.10], [-0.15, 0.30, 0.20]),   // right front leg
    ];
    boxes.extend_from_slice(front);
    let (mut v, mut f) = (vec![], vec![]);
    for (lo, hi) in boxes {
        let (bv, bf) = cuboid(lo, hi, v.len() as u32);
        v.extend(bv);
        f.extend(bf);
    }
    (v, f)
}

/// The front of the body as a short centred head mass.
fn spider_head() -> Vec<(V3, V3)> {
    vec![([-0.22, 0.18, 0.35], [0.22, 0.62, 0.42])]
}

/// The same front as a thin pointed spine tip.
fn spider_spine_tip() -> Vec<(V3, V3)> {
    vec![([-0.02, 0.36, 0.35], [0.02, 0.40, 0.40])]
}

/// The same front as a left-right pair of off-centre blades, no mass on the
/// midline.
fn spider_front_blades() -> Vec<(V3, V3)> {
    vec![
        ([0.05, 0.16, 0.34], [0.15, 0.60, 0.44]),
        ([-0.15, 0.16, 0.34], [-0.05, 0.60, 0.44]),
    ]
}

#[test]
fn a_short_centred_head_branch_extends_the_trunk_into_a_head() {
    let (v, f) = short_headed_spider(&spider_head());
    let body = Body::build(&v, &f, 128);
    let an = Anatomy::read(&body);
    let names: Vec<&str> = an.limbs.iter().map(|l| l.name.as_str()).collect();
    assert!(
        body.parts.iter().any(|p| p.head_end),
        "the short head end did not run with the trunk: {names:?}"
    );
    // the spine runs through the head end to its front (the head mass ends at
    // z = 0.42), not stopping at the front legs
    let tip = an.spine.last().unwrap()[2];
    assert!(tip > 0.40, "the spine stops at z = {tip}: {names:?}");
    assert!(
        !an.limbs.iter().any(|l| l.role == Role::Head),
        "the short head end was made a separate limb: {names:?}"
    );
}

#[test]
fn a_pointed_spine_tip_does_not_become_a_head() {
    let (v, f) = short_headed_spider(&spider_spine_tip());
    let body = Body::build(&v, &f, 128);
    let an = Anatomy::read(&body);
    let names: Vec<&str> = an.limbs.iter().map(|l| l.name.as_str()).collect();
    assert!(
        !body.parts.iter().any(|p| p.head_end) && !an.limbs.iter().any(|l| l.role == Role::Head),
        "a headless pointed tip was renamed a head: {names:?}"
    );
}

#[test]
fn a_limb_only_front_does_not_become_a_head() {
    let (v, f) = short_headed_spider(&spider_front_blades());
    let body = Body::build(&v, &f, 128);
    let an = Anatomy::read(&body);
    let names: Vec<&str> = an.limbs.iter().map(|l| l.name.as_str()).collect();
    assert!(
        !body.parts.iter().any(|p| p.head_end) && !an.limbs.iter().any(|l| l.role == Role::Head),
        "a pair of side blades was renamed a head: {names:?}"
    );
}

/// Ears on a head: a small left-right pair at the end of the neck is a bump
/// pair, so the head stays a limb and the ears do not split the trunk.
#[test]
fn a_pair_of_ears_on_the_head_keeps_the_head_a_limb() {
    let mut boxes: Vec<(V3, V3)> = vec![
        ([-0.15, 0.45, -0.45], [0.15, 0.75, 0.45]),  // body
        ([0.07, 0.0, 0.30], [0.15, 0.50, 0.40]),     // front left leg
        ([-0.15, 0.0, 0.30], [-0.07, 0.50, 0.40]),   // front right leg
        ([0.07, 0.0, -0.40], [0.15, 0.50, -0.30]),   // hind left leg
        ([-0.15, 0.0, -0.40], [-0.07, 0.50, -0.30]), // hind right leg
        ([-0.06, 0.65, 0.40], [0.06, 0.95, 0.52]),   // neck
        ([-0.08, 0.85, 0.48], [0.08, 1.0, 0.75]),    // head
        ([-0.03, 0.62, -0.85], [0.03, 0.68, -0.40]), // tail
        ([0.04, 0.93, 0.50], [0.11, 1.30, 0.62]),    // left ear
        ([-0.11, 0.93, 0.50], [-0.04, 1.30, 0.62]),  // right ear
    ];
    let (mut v, mut f) = (vec![], vec![]);
    for (lo, hi) in boxes.drain(..) {
        let (bv, bf) = cuboid(lo, hi, v.len() as u32);
        v.extend(bv);
        f.extend(bf);
    }
    let body = Body::build(&v, &f, 128);
    let an = Anatomy::read(&body);
    let names: Vec<&str> = an.limbs.iter().map(|l| l.name.as_str()).collect();
    assert!(names.contains(&"neck"), "no neck among {names:?}");
    assert!(
        names.iter().all(|n| !n.starts_with("extra")),
        "ears became limbs: {names:?}"
    );
}

/// Knees where another rig has them.
#[test]
fn a_hint_moves_the_knees() {
    let (v, f) = box_dog();
    let body = Body::build(&v, &f, 96);
    let an = Anatomy::read(&body);
    let leg = an
        .limbs
        .iter()
        .position(|l| l.name == "leg_front.L")
        .unwrap();
    let l = &an.limbs[leg];
    let own = l.length - l.emerge;
    // a hint with joints at 30% and 55% of the way down that leg (legs this
    // short have room for one of them between the hip and the foot: the knee)
    let at = |f: f64| l.at(l.emerge + own * f).0;
    // (on both front legs: the other side's are these mirrored)
    let mut hint: Vec<crate::skeleton::Bone> = vec![];
    for &f in &[0.3, 0.55] {
        for side in [1.0, -1.0] {
            let p = at(f);
            let q = at(f + 0.1);
            hint.push(crate::skeleton::Bone {
                name: "j".into(),
                parent: None,
                head: [side * p[0], p[1], p[2]],
                tail: [side * q[0], q[1], q[2]],
                limb: None,
                trunk: false,
                index: 0,
                inside: false,
                radius: 0.0,
                deforms: true,
            });
        }
    }
    let sk = Skeleton::fit_with(&body, &an, Some(&hint));
    let heads: Vec<f64> = sk
        .bones
        .iter()
        .filter(|b| b.limb == Some(leg))
        .map(|b| b.head[1])
        .collect();
    let want = at(0.3)[1];
    assert!(
        heads.iter().any(|h| (h - want).abs() < 0.03),
        "no joint at height {want}: {heads:?}"
    );
    // the right leg gets the same joints as the left
    let right = an
        .limbs
        .iter()
        .position(|l| l.name == "leg_front.R")
        .unwrap();
    let n = |li: usize| sk.bones.iter().filter(|b| b.limb == Some(li)).count();
    assert_eq!(n(leg), n(right));
}

/// A horn modelled as its own piece, floating a little above the head: no
/// bone reaches it through the solid, so it goes to the nearest bone in a
/// straight line (a neck or head bone), not to the hips.
#[test]
fn a_separate_piece_goes_to_its_nearest_bone() {
    let (mut v, mut f) = box_dog();
    // the head end of the box dog is +Z; put a small block just above it
    let (lo, hi) = {
        let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
        for p in &v {
            for a in 0..3 {
                lo[a] = lo[a].min(p[a]);
                hi[a] = hi[a].max(p[a]);
            }
        }
        (lo, hi)
    };
    let size = (hi[2] - lo[2]).max(hi[1] - lo[1]);
    let at = [0.0, hi[1] + 0.05 * size, hi[2] - 0.08 * size];
    let (hv, hf) = cuboid(
        [at[0] - 0.04 * size, at[1], at[2] - 0.04 * size],
        [
            at[0] + 0.04 * size,
            at[1] + 0.08 * size,
            at[2] + 0.04 * size,
        ],
        v.len() as u32,
    );
    let horn: Vec<usize> = (v.len()..v.len() + hv.len()).collect();
    v.extend(hv);
    f.extend(hf);
    let body = Body::build(&v, &f, 96);
    let an = Anatomy::read(&body);
    let sk = Skeleton::fit(&body, &an);
    let skin = weights::skin(&body, &sk, &v, &f, weights::BLEND);
    for &i in &horn {
        let name = &sk.bones[skin.joints[i][0] as usize].name;
        assert!(!name.contains("hips"), "the horn rides on {name}");
        let sum: f32 = skin.weights[i].iter().sum();
        assert!((sum - 1.0).abs() < 1e-4);
    }
}

/// The bench's hand-made files put a scale node over the armature that
/// the mesh node never sees: a vertex read through its joint rests where
/// the bone is.
#[test]
fn skin_rest_reads_a_vertex_through_its_joint() {
    use skintokens_geom::geom;
    use skintokens_geom::glb::skin_rest;
    let world = geom::from_trs([1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0], [6.0, 6.0, 6.0]);
    let near = |a: Option<V3>, b: [f64; 3]| {
        let a = a.unwrap();
        assert!((0..3).all(|i| (a[i] - b[i]).abs() < 1e-9), "{a:?} vs {b:?}");
    };
    near(
        skin_rest([0.1, 0.2, 0.3], &[(0, 1.0)], &[world], &[geom::IDENTITY]),
        [1.6, 1.2, 1.8],
    );
    let other = geom::from_trs([-1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0], [6.0, 6.0, 6.0]);
    near(
        skin_rest(
            [0.1, 0.2, 0.3],
            &[(0, 0.5), (1, 0.5)],
            &[world, other],
            &[geom::IDENTITY, geom::IDENTITY],
        ),
        [0.6, 1.2, 1.8],
    );
    assert_eq!(
        skin_rest([0.1, 0.2, 0.3], &[(0, 0.0)], &[world], &[geom::IDENTITY]),
        None
    );
}

/// A separate thick block (a pedestal or shield) deeper than a single point
/// of the torso must not steal the body's seed from the main creature.
#[test]
fn seed_stays_in_the_creature_beside_a_smaller_thick_block() {
    let (mut v, mut f) = box_dog();
    // Smaller total volume than the dog, thicker radius than the dog's torso.
    let (pv, pf) = cuboid([0.60, 0.0, -0.18], [0.96, 0.36, 0.18], v.len() as u32);
    v.extend(pv);
    f.extend(pf);
    let body = Body::build(&v, &f, 96);
    let an = Anatomy::read(&body);
    assert_eq!(an.kind, Kind::FourLegged);
    assert!(body.solid.center(body.seed)[0].abs() < 0.2);
}

/// Wide spread wings high on the body must not widen the midline enough to
/// swallow narrow legs underneath into the centre line.
#[test]
fn spread_wings_do_not_swallow_narrow_legs() {
    let boxes: [(V3, V3); 5] = [
        ([-0.10, 0.35, -0.12], [0.10, 0.70, 0.12]),  // body
        ([0.04, 0.0, -0.04], [0.09, 0.38, 0.04]),    // left leg (x ~ 0.065, < 6% of 2.0m wingspan)
        ([-0.09, 0.0, -0.04], [-0.04, 0.38, 0.04]),  // right leg
        ([0.08, 0.49, -0.26], [1.00, 0.55, 0.26]),   // left wing (2.0m span, flat sheet)
        ([-1.00, 0.49, -0.26], [-0.08, 0.55, 0.26]), // right wing
    ];
    let (mut v, mut f) = (vec![], vec![]);
    for (lo, hi) in boxes {
        let (bv, bf) = cuboid(lo, hi, v.len() as u32);
        v.extend(bv);
        f.extend(bf);
    }
    let body = Body::build(&v, &f, 96);
    let an = Anatomy::read(&body);
    assert_eq!(an.kind, Kind::Winged);
    let legs = an.limbs.iter().filter(|l| l.role == Role::Leg).count();
    assert_eq!(
        legs,
        2,
        "{:?}",
        an.limbs.iter().map(|l| &l.name).collect::<Vec<_>>()
    );
}

#[test]
fn fields_at_handles_nan_query_without_nan_weights() {
    let (v, f) = box_dog();
    let body = Body::build(&v, &f, 48);
    let an = Anatomy::read(&body);
    let sk = Skeleton::fit(&body, &an);
    let fields = weights::Fields::build(&body, &sk);
    let mut out = vec![0.0f32; sk.bones.len()];
    fields.at(&body, [f64::NAN, 0.5, 0.0], &mut out);
    assert!(
        out.iter().all(|x| !x.is_nan()),
        "Fields::at must not emit NaN for non-finite coordinates: {out:?}"
    );
}

#[test]
fn solid_build_with_zero_res_does_not_divide_by_zero() {
    let (v, f) = box_dog();
    let s = crate::solid::Solid::build(&v, &f, 0);
    assert!(s.cell.is_finite() && s.cell > 0.0);
    assert!(!s.inside.is_empty());
}
