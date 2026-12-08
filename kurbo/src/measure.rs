// Copyright 2026 the Kurbo Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! Paths parametrized by arc length.

// #![expect(
//     clippy::neg_cmp_op_on_partial_ord,
//     reason = "Comparisons are written so that a NaN takes the branch that is safe for it."
// )]

use alloc::vec;
use alloc::vec::Vec;

use crate::common::GAUSS_LEGENDRE_COEFFS_4;
use crate::{
    Affine, Circle, CubicBez, Line, ParamCurve, ParamCurveDeriv, PathEl, PathSeg, Point, QuadBez,
    Vec2,
};

#[cfg(not(feature = "std"))]
use crate::common::FloatFuncs;

/// The accuracy of the arc length of a cubic below which it is not refined, relative to the length
/// of its control polygon.
const ARCLEN_FLOOR: f64 = 1e-12;

/// The number of equal parameter intervals the arc length table of a cubic
/// starts with. Each is bisected until its arc length is accurate enough.
const TABLE_INITIAL_INTERVALS: usize = 8;

/// The largest number of times an interval of the arc length table is
/// bisected. Only an interval containing a point where the derivative of the
/// cubic vanishes comes near this.
const TABLE_MAX_DEPTH: usize = 24;

/// The largest number of iterations in the inversion of the arc length.
///
/// Newton's method takes about two from the initial guess. More are only
/// needed near a point where the derivative of the cubic vanishes, where the
/// iteration falls back to bisection.
const INVERSION_MAX_ITER: usize = 32;

/// The step of the inversion of the arc length, as a fraction of the
/// interval of the table, after which the iteration ends.
///
/// Newton's method converges quadratically, so the error that remains after
/// a step of this size is of the order of its square.
const INVERSION_STEP: f64 = 1e-7;

/// The speed of a cubic, as a fraction of the length of its control
/// polygon, below which its derivative is taken to vanish, and its
/// direction not to be that of the tangent.
const VANISHING_SPEED: f64 = 1e-12;

/// The largest distance of the inner control points of a cubic from its
/// chord, as a fraction of the length of the chord, at which the cubic is a
/// line.
const STRAIGHT_EPSILON: f64 = 1e-12;

/// One subpath of a path, parametrized by arc length.
///
/// A measure gives the point of the subpath at a distance along it, and the
/// direction of the subpath there. With `G(s)` the point at the arc length
/// `s`, `T(s)` the unit tangent and `N(s)` the unit normal, which is `T(s)`
/// turned by a quarter turn from the positive x axis toward the positive y
/// axis, it provides two ways of laying a shape out along the subpath. The
/// shape is given in the coordinates of a line of text: `x` is the arc
/// length, and `y` the distance from the subpath along its normal. A measure
/// along the x axis leaves the shape where it is.
///
/// * [`placement`] is the rigid motion that takes the point `(s, 0)` to
///   `G(s)` and the x axis to the tangent there. It moves a shape onto the
///   subpath without distorting it.
/// * [`offset_point`] is the map `(x, y) ↦ G(x) + y N(x)`, which bends a
///   shape along the subpath. Lengths along the subpath are preserved on it,
///   where `y = 0`, and stretched or compressed away from it.
///   [`map_control_points`] applies the map to a path.
///
/// These are the `align` and the `stretch` methods of text on a path in SVG.
///
/// In a y-down coordinate system the normal points to the right of the
/// direction of travel, so that points with negative `y` (above the
/// baseline, for text) are on the left.
///
/// # Arc lengths before the start and beyond the end
///
/// Every arc length has a point. An open subpath continues straight along
/// its tangent before its start and beyond its end, and a closed one is
/// traversed again. A shape may thus extend past the ends of the subpath.
/// Whether it should be there at all is for the caller to decide, by
/// [`length`] and [`is_closed`]: SVG, for one, does not render a glyph
/// whose middle is not on the path.
///
/// # Corners
///
/// At a corner of the subpath the tangent is that of the side that follows
/// it. The map of [`offset_point`] is not continuous there.
///
/// # Examples
///
/// ```
/// use kurbo::{BezPath, PathMeasure, Rect, Shape, map_control_points};
///
/// let mut path = BezPath::new();
/// path.move_to((0.0, 0.0));
/// path.curve_to((30.0, -20.0), (60.0, 20.0), (100.0, 0.0));
/// path.line_to((150.0, 0.0));
/// let measure = PathMeasure::from_path(&path, 0.01).next().unwrap();
///
/// // A shape on the x axis, with its middle at half the length of the path.
/// let mid = 0.5 * measure.length();
/// let shape = Rect::new(mid - 5.0, -8.0, mid + 5.0, 0.0).to_path(0.1);
///
/// // Place it on the path by its middle, without distorting it.
/// let placed = measure.placement(mid) * &shape;
/// // Or bend it along the path.
/// let bent = map_control_points(&shape, |p| measure.offset_point(p));
///
/// let distance = placed.bounding_box().center() - bent.bounding_box().center();
/// assert!(distance.hypot() < 0.5);
/// ```
///
/// [`placement`]: PathMeasure::placement
/// [`offset_point`]: PathMeasure::offset_point
/// [`length`]: PathMeasure::length
/// [`is_closed`]: PathMeasure::is_closed
/// [`map_control_points`]: crate::map_control_points
#[derive(Clone, Debug)]
pub struct PathMeasure {
    /// The spans, in order. There is at least one.
    spans: Vec<Span>,
    /// The arc length of the subpath.
    length: f64,
    closed: bool,
}

/// One span of a measure.
#[derive(Clone, Debug)]
struct Span {
    kind: SpanKind,
    /// The arc length of the subpath at the start of the span.
    start: f64,
    /// The arc length of the span.
    len: f64,
}

#[derive(Clone, Debug)]
enum SpanKind {
    Line(LineSpan),
    Arc(ArcSpan),
    Cubic(CubicSpan),
}

/// The point and the unit tangent of a subpath at one arc length.
#[derive(Clone, Copy, Debug)]
struct Frame {
    point: Point,
    tangent: Vec2,
}

impl Frame {
    #[inline(always)]
    fn normal(&self) -> Vec2 {
        self.tangent.turn_90()
    }
}

/// A straight span.
#[derive(Clone, Copy, Debug)]
struct LineSpan {
    p0: Point,
    p1: Point,
    /// The unit vector from `p0` to `p1`.
    tangent: Vec2,
}

impl LineSpan {
    /// The span from `p0` to `p1`, and its length.
    fn new(p0: Point, p1: Point) -> (Self, f64) {
        let d = p1 - p0;
        let len = d.hypot();
        let tangent = d / len;
        (Self { p0, p1, tangent }, len)
    }

    #[inline(always)]
    fn frame(&self, s: f64) -> Frame {
        Frame {
            point: self.p0 + s * self.tangent,
            tangent: self.tangent,
        }
    }
}

/// A span that is a whole circle.
#[derive(Clone, Copy, Debug)]
struct ArcSpan {
    center: Point,
    /// The radius, which is not negative.
    radius: f64,
    /// The angle of the point at which the span starts.
    start_angle: f64,
    /// The direction of travel: 1 for increasing angles, -1 for decreasing
    /// ones.
    direction: f64,
}

impl ArcSpan {
    #[inline(always)]
    fn frame(&self, s: f64) -> Frame {
        // A circle without a radius is its center, for every arc length.
        let turned = if self.radius > 0.0 {
            self.direction * s / self.radius
        } else {
            0.0
        };
        let (sin, cos) = (self.start_angle + turned).sin_cos();
        Frame {
            point: self.center + self.radius * Vec2::new(cos, sin),
            tangent: self.direction * Vec2::new(-sin, cos),
        }
    }
}

/// A knot of the arc length table of a cubic span.
#[derive(Clone, Copy, Debug)]
struct TableKnot {
    /// The parameter of the cubic.
    u: f64,
    /// The arc length from the start.
    s: f64,
    /// The speed, which is the derivative of the arc length.
    speed: f64,
}

/// A span that is a cubic Bézier, with a table of its arc length.
///
/// Between two knots of the table, the arc length from the first of them is
/// that of [`gauss_arclen`]. The table is refined until that is within the
/// accuracy of the span, and the arc length is inverted by Newton's method
/// on it, so that the parameter is a continuous function of the arc length.
#[derive(Clone, Debug)]
struct CubicSpan {
    c: CubicBez,
    /// The first derivative of `c`.
    q: QuadBez,
    /// The knots of the arc length table, increasing in parameter and in
    /// arc length.
    table: Vec<TableKnot>,
    /// The arc length.
    len: f64,
    /// The unit tangents at the start and at the end.
    tangents: [Vec2; 2],
    /// The square of the speed below which the derivative is taken to
    /// vanish.
    vanishing: f64,
    /// The accuracy that the table was made with.
    accuracy: f64,
}

impl CubicSpan {
    /// The span of `c`, whose arc length is within `accuracy`.
    fn new(c: CubicBez, accuracy: f64) -> Self {
        let q = c.deriv();
        let scale = (c.p1 - c.p0).hypot() + (c.p2 - c.p1).hypot() + (c.p3 - c.p2).hypot();
        let floor = ARCLEN_FLOOR * scale;
        // Written so that an accuracy that is not a positive number yields
        // the floor.
        let eps = if accuracy > floor { accuracy } else { floor };
        let mut table = Vec::with_capacity(2 * TABLE_INITIAL_INTERVALS + 1);
        table.push(TableKnot {
            u: 0.0,
            s: 0.0,
            speed: q.eval(0.0).to_vec2().hypot(),
        });
        let n = TABLE_INITIAL_INTERVALS as f64;
        for i in 0..TABLE_INITIAL_INTERVALS {
            let (a, b) = (i as f64 / n, (i + 1) as f64 / n);
            push_knots(&q, a, b, eps / n, 0, &mut table);
        }
        let len = table.last().map_or(0.0, |knot| knot.s);
        // Where the derivative vanishes at an end, as where a handle has
        // zero length, the tangent is that of the control polygon.
        let (tan0, tan1) = PathSeg::Cubic(c).tangents();
        Self {
            c,
            q,
            table,
            len,
            tangents: [unit(tan0), unit(tan1)],
            vanishing: (VANISHING_SPEED * VANISHING_SPEED) * scale * scale,
            accuracy,
        }
    }

    /// The parameter of the cubic at the arc length `s`, which is in the
    /// interior of the span.
    fn inv_arclen(&self, s: f64) -> f64 {
        // The first knot beyond `s`, and so the interval that contains it.
        let i = self
            .table
            .partition_point(|knot| knot.s <= s)
            .clamp(1, self.table.len() - 1);
        let (a, b) = (self.table[i - 1], self.table[i]);
        let ds = b.s - a.s;
        let du = b.u - a.u;
        if !(ds > 0.0) {
            return a.u;
        }
        let tau = (s - a.s) / ds;
        // The initial guess is the cubic Hermite interpolant of the
        // parameter as a function of the arc length, whose derivative is
        // the reciprocal of the speed.
        let linear = a.u + tau * du;
        let (m0, m1) = (ds / a.speed, ds / b.speed);
        let tau2 = tau * tau;
        let tau3 = tau2 * tau;
        let guess = a.u
            + (tau3 - 2.0 * tau2 + tau) * m0
            + (3.0 * tau2 - 2.0 * tau3) * du
            + (tau3 - tau2) * m1;
        // Written so that a guess that is not finite, as where the speed
        // vanishes at a knot, is replaced.
        let mut t = if guess >= a.u && guess <= b.u {
            guess
        } else {
            linear
        };
        // Newton's method on the arc length from the knot, within a bracket
        // that falls back to bisection, since the speed may vanish.
        let (mut lo, mut hi) = (a.u, b.u);
        for _ in 0..INVERSION_MAX_ITER {
            let g = a.s + gauss_arclen(&self.q, a.u, t) - s;
            if g == 0.0 {
                break;
            }
            if g > 0.0 {
                hi = t;
            } else {
                lo = t;
            }
            let mut next = t - g / self.q.eval(t).to_vec2().hypot();
            // Written so that a NaN results in bisection.
            if !(next >= lo && next <= hi) {
                next = 0.5 * (lo + hi);
            }
            let step = next - t;
            t = next;
            if step.abs() <= INVERSION_STEP * du {
                break;
            }
        }
        t
    }

    #[inline(always)]
    fn frame(&self, s: f64) -> Frame {
        // Written so that a NaN yields the start.
        let u = if !(s > 0.0) {
            0.0
        } else if !(s < self.len) {
            1.0
        } else {
            self.inv_arclen(s)
        };
        let d = self.q.eval(u).to_vec2();
        let speed_squared = d.hypot2();
        let tangent = if speed_squared > self.vanishing && speed_squared.is_finite() {
            d / speed_squared.sqrt()
        } else {
            // The derivative vanishes here: at an end, or at a cusp, where
            // the cubic has no tangent and that of the nearer end stands in
            // for it.
            self.tangents[usize::from(u > 0.5)]
        };
        Frame {
            point: self.c.eval(u),
            tangent,
        }
    }

    fn reversed(&self) -> Self {
        let c = CubicBez::new(self.c.p3, self.c.p2, self.c.p1, self.c.p0);
        Self::new(c, self.accuracy)
    }
}

/// `v` as a unit vector. A vector that has no direction is treated as
/// pointing along the positive x axis.
fn unit(v: Vec2) -> Vec2 {
    let len = v.hypot();
    if len > 0.0 && len.is_finite() {
        v / len
    } else {
        Vec2::new(1.0, 0.0)
    }
}

/// The arc length of the curve with the derivative `q` over the parameter
/// range from `t0` to `t1`, by Gauss-Legendre quadrature with four points.
#[inline(always)]
fn gauss_arclen(q: &QuadBez, t0: f64, t1: f64) -> f64 {
    let mid = 0.5 * (t0 + t1);
    let half = 0.5 * (t1 - t0);
    let sum: f64 = GAUSS_LEGENDRE_COEFFS_4
        .iter()
        .map(|(w, x)| w * q.eval(mid + half * x).to_vec2().hypot())
        .sum();
    sum * half
}

/// Append to `table` the knots of the arc length table for the parameter
/// range from `a` to `b`, bisecting it until [`gauss_arclen`] is within
/// `eps` over the range.
///
/// The arc length of an interval is the value of [`gauss_arclen`] over the
/// whole of it, which is what the inversion of the arc length arrives at
/// for the end of the interval.
fn push_knots(q: &QuadBez, a: f64, b: f64, eps: f64, depth: usize, table: &mut Vec<TableKnot>) {
    let mid = 0.5 * (a + b);
    let whole = gauss_arclen(q, a, b);
    let halves = gauss_arclen(q, a, mid) + gauss_arclen(q, mid, b);
    // Written so that a NaN ends the recursion.
    if depth >= TABLE_MAX_DEPTH || !((whole - halves).abs() > eps) {
        let start = table.last().map_or(0.0, |knot| knot.s);
        table.push(TableKnot {
            u: b,
            s: start + whole,
            speed: q.eval(b).to_vec2().hypot(),
        });
    } else {
        push_knots(q, a, mid, 0.5 * eps, depth + 1, table);
        push_knots(q, mid, b, 0.5 * eps, depth + 1, table);
    }
}

/// Whether `c` is a line, traveled without turning back.
fn is_straight(c: &CubicBez) -> bool {
    let chord = c.p3 - c.p0;
    let limit = STRAIGHT_EPSILON * chord.hypot2();
    let (d01, d12, d23) = (c.p1 - c.p0, c.p2 - c.p1, c.p3 - c.p2);
    limit > 0.0
        && d01.cross(chord).abs() <= limit
        && d23.cross(chord).abs() <= limit
        && d01.dot(chord) >= 0.0
        && d12.dot(chord) >= 0.0
        && d23.dot(chord) >= 0.0
}

impl SpanKind {
    /// The span of the line from `p0` to `p1`, and its length.
    fn line(p0: Point, p1: Point) -> (Self, f64) {
        let (line, len) = LineSpan::new(p0, p1);
        (Self::Line(line), len)
    }

    /// The span of `c`, whose arc length is within `accuracy`, and its
    /// length.
    fn cubic(c: CubicBez, accuracy: f64) -> (Self, f64) {
        if is_straight(&c) {
            Self::line(c.p0, c.p3)
        } else {
            let cubic = CubicSpan::new(c, accuracy);
            let len = cubic.len;
            (Self::Cubic(cubic), len)
        }
    }

    /// The point and the unit tangent at the arc length `s` from the start
    /// of the span.
    ///
    /// An arc length may be outside of the span by a rounding error, so
    /// this is defined, and continuous, for every `s`.
    #[inline(always)]
    fn frame(&self, s: f64) -> Frame {
        match self {
            Self::Line(line) => line.frame(s),
            Self::Arc(arc) => arc.frame(s),
            Self::Cubic(cubic) => cubic.frame(s),
        }
    }

    /// The span traveled in the other direction.
    fn reversed(&self) -> Self {
        match self {
            Self::Line(line) => Self::Line(LineSpan {
                p0: line.p1,
                p1: line.p0,
                tangent: -line.tangent,
            }),
            // A circle begins and ends at the same point.
            Self::Arc(arc) => Self::Arc(ArcSpan {
                direction: -arc.direction,
                ..*arc
            }),
            Self::Cubic(cubic) => Self::Cubic(cubic.reversed()),
        }
    }
}

/// The subpaths of a path as it is read.
struct Subpaths<I> {
    elements: I,
    /// The start of the current subpath and the current point, once the
    /// path has begun.
    current: Option<(Point, Point)>,
    tolerance: f64,
}

impl<I: Iterator<Item = PathEl>> Subpaths<I> {
    /// The measure of the next subpath that has length.
    fn next_measure(&mut self) -> Option<PathMeasure> {
        loop {
            let mut segments = Vec::new();
            let mut closed = false;
            let mut exhausted = false;
            // Read the segments of one subpath.
            loop {
                let Some(el) = self.elements.next() else {
                    exhausted = true;
                    break;
                };
                match (el, self.current) {
                    (PathEl::MoveTo(p), _) => {
                        self.current = Some((p, p));
                        if !segments.is_empty() {
                            break;
                        }
                    }
                    // As for `segments`, a path that does not begin with a
                    // `MoveTo` begins at the end of its first element.
                    (PathEl::LineTo(p) | PathEl::QuadTo(_, p) | PathEl::CurveTo(_, _, p), None) => {
                        self.current = Some((p, p));
                    }
                    (PathEl::ClosePath, None) => {}
                    (PathEl::LineTo(p), Some((start, last))) => {
                        segments.push(PathSeg::Line(Line::new(last, p)));
                        self.current = Some((start, p));
                    }
                    (PathEl::QuadTo(p1, p2), Some((start, last))) => {
                        segments.push(PathSeg::Quad(QuadBez::new(last, p1, p2)));
                        self.current = Some((start, p2));
                    }
                    (PathEl::CurveTo(p1, p2, p3), Some((start, last))) => {
                        segments.push(PathSeg::Cubic(CubicBez::new(last, p1, p2, p3)));
                        self.current = Some((start, p3));
                    }
                    (PathEl::ClosePath, Some((start, last))) => {
                        if last != start {
                            segments.push(PathSeg::Line(Line::new(last, start)));
                        }
                        // What follows without a `MoveTo` is a subpath that
                        // begins where this one did.
                        self.current = Some((start, start));
                        if !segments.is_empty() {
                            closed = true;
                            break;
                        }
                    }
                }
            }
            let measure = PathMeasure::from_segments(&segments, closed, self.tolerance);
            if measure.is_some() || exhausted {
                return measure;
            }
        }
    }
}

impl PathMeasure {
    /// Create a measure for each subpath of a path that has length, in the
    /// order of the path.
    ///
    /// A subpath is closed if it ends with a [`ClosePath`], and open
    /// otherwise. Segments without length, and those that are not finite,
    /// are left out, and so is a subpath that has no others.
    ///
    /// `tolerance` is the accuracy of the arc length: the point that a
    /// measure gives for an arc length is within `tolerance` of the point of
    /// the subpath at that arc length, and its [`length`] within `tolerance`
    /// of the length of the subpath.
    ///
    /// Creating a measure computes a table of the arc length of each curve
    /// of the subpath, so a measure should be created once and reused.
    ///
    /// # Examples
    ///
    /// ```
    /// use kurbo::{PathMeasure, Rect, Shape};
    ///
    /// let rect = Rect::new(0.0, 0.0, 30.0, 20.0);
    /// let mut measures = PathMeasure::from_path(rect.path_elements(0.1), 1e-6);
    /// let measure = measures.next().unwrap();
    /// assert!(measures.next().is_none());
    /// assert!(measure.is_closed());
    /// assert_eq!(measure.length(), 100.0);
    /// ```
    ///
    /// [`ClosePath`]: PathEl::ClosePath
    /// [`length`]: PathMeasure::length
    pub fn from_path(
        path: impl IntoIterator<Item = PathEl>,
        tolerance: f64,
    ) -> impl Iterator<Item = Self> {
        let mut subpaths = Subpaths {
            elements: path.into_iter().fuse(),
            current: None,
            tolerance,
        };
        core::iter::from_fn(move || subpaths.next_measure())
    }

    /// The measure of the subpath with the given segments, or `None` if it
    /// has no length.
    fn from_segments(segments: &[PathSeg], closed: bool, tolerance: f64) -> Option<Self> {
        // The arc length of a line is exact, so the curves share the
        // tolerance.
        let curves = segments
            .iter()
            .filter(|seg| !matches!(seg, PathSeg::Line(_)))
            .count();
        let accuracy = tolerance / curves.max(1) as f64;
        let mut spans = Vec::with_capacity(segments.len());
        let mut length = 0.0;
        for seg in segments {
            let (kind, len) = match *seg {
                PathSeg::Line(line) => SpanKind::line(line.p0, line.p1),
                PathSeg::Quad(quad) => SpanKind::cubic(quad.raise(), accuracy),
                PathSeg::Cubic(cubic) => SpanKind::cubic(cubic, accuracy),
            };
            // Written so that a span whose length is not a number is left
            // out.
            if len > 0.0 && len.is_finite() {
                spans.push(Span {
                    kind,
                    start: length,
                    len,
                });
                length += len;
            }
        }
        (!spans.is_empty() && length.is_finite()).then_some(Self {
            spans,
            length,
            closed,
        })
    }

    /// Create a closed measure along `circle`, starting at the point at
    /// `start_angle` and traveling in the direction of increasing angle.
    ///
    /// Angles are measured as for [`Arc`](crate::Arc): in radians from the
    /// positive x axis toward the positive y axis, which is clockwise in a
    /// y-down coordinate system. The normal points to the center, so that
    /// [`offset_point`] maps points with negative `y` to the outside of the
    /// circle. See [`reversed`] for the other direction of travel, which
    /// maps them to the inside.
    ///
    /// Unlike the measure of a path that approximates the circle, this one
    /// is exact.
    ///
    /// # Examples
    ///
    /// ```
    /// use kurbo::{Circle, PathMeasure, Point};
    ///
    /// let circle = Circle::new((100.0, 100.0), 50.0);
    /// // Start at the leftmost point of the circle, traveling clockwise.
    /// let measure = PathMeasure::circle(circle, std::f64::consts::PI);
    /// // A quarter of the way around, 10 above the baseline, is above the
    /// // top of the circle.
    /// let top = measure.offset_point(Point::new(0.25 * measure.length(), -10.0));
    /// assert!((top - Point::new(100.0, 40.0)).hypot() < 1e-9);
    /// ```
    ///
    /// [`offset_point`]: PathMeasure::offset_point
    /// [`reversed`]: PathMeasure::reversed
    pub fn circle(circle: Circle, start_angle: f64) -> Self {
        let radius = circle.radius.abs();
        let length = core::f64::consts::TAU * radius;
        let arc = ArcSpan {
            center: circle.center,
            radius,
            start_angle,
            direction: 1.0,
        };
        Self {
            spans: vec![Span {
                kind: SpanKind::Arc(arc),
                start: 0.0,
                len: length,
            }],
            length,
            closed: true,
        }
    }

    /// The same curve, traveled in the other direction.
    ///
    /// The point at the arc length `s` of the result is the point at
    /// `self.length() - s` of `self`, and the normal points to the other
    /// side.
    #[must_use]
    pub fn reversed(&self) -> Self {
        let mut start = 0.0;
        let spans = self
            .spans
            .iter()
            .rev()
            .map(|span| {
                let reversed = Span {
                    kind: span.kind.reversed(),
                    start,
                    len: span.len,
                };
                start += span.len;
                reversed
            })
            .collect();
        Self {
            spans,
            length: self.length,
            closed: self.closed,
        }
    }

    /// The arc length of the subpath.
    #[inline]
    pub fn length(&self) -> f64 {
        self.length
    }

    /// Whether the subpath is closed, so that arc lengths before its start
    /// and beyond its end traverse it again.
    #[inline]
    pub fn is_closed(&self) -> bool {
        self.closed
    }

    /// The point and the unit tangent at the arc length `s`.
    fn frame(&self, s: f64) -> Frame {
        if self.closed {
            let s = s.rem_euclid(self.length);
            // The remainder is rounded, so it may be the length itself, and
            // it is not a number for a subpath that is a point.
            self.frame_within(if s < self.length { s } else { 0.0 })
        } else if !(s >= 0.0) {
            // Written so that a NaN remains one.
            let mut frame = self.spans[0].kind.frame(0.0);
            frame.point += s * frame.tangent;
            frame
        } else if s > self.length {
            let last = &self.spans[self.spans.len() - 1];
            let mut frame = last.kind.frame(last.len);
            frame.point += (s - self.length) * frame.tangent;
            frame
        } else {
            self.frame_within(s)
        }
    }

    /// The point and the unit tangent at the arc length `s`, which is not
    /// negative and at most the length of the subpath.
    fn frame_within(&self, s: f64) -> Frame {
        // A knot is on the span that begins at it.
        let after = self.spans.partition_point(|span| span.start <= s);
        let span = &self.spans[after.saturating_sub(1)];
        span.kind.frame(s - span.start)
    }

    /// The rigid motion that takes the point `(s, 0)` to the point of the
    /// subpath at the arc length `s`, and the x axis to the tangent there.
    ///
    /// This places a shape on the subpath without distorting it. It agrees
    /// with the map of [`offset_point`] at `(s, 0)`, to first order.
    ///
    /// For a glyph, `s` is commonly the arc length of the middle of its
    /// advance, as for text on a path in SVG:
    ///
    /// ```
    /// use kurbo::{Affine, Circle, PathMeasure, Rect, Shape};
    ///
    /// let measure = PathMeasure::circle(Circle::new((0.0, 0.0), 100.0), 0.0);
    /// // The outline of a glyph, in its own coordinates.
    /// let outline = Rect::new(1.0, -7.0, 5.0, 0.0).to_path(0.1);
    /// let (pen_x, advance) = (40.0, 6.0);
    /// let placed = measure.placement(pen_x + 0.5 * advance)
    ///     * Affine::translate((pen_x, 0.0))
    ///     * outline;
    /// ```
    ///
    /// [`offset_point`]: PathMeasure::offset_point
    pub fn placement(&self, s: f64) -> Affine {
        let frame = self.frame(s);
        let (tangent, normal) = (frame.tangent, frame.normal());
        Affine::new([
            tangent.x,
            tangent.y,
            normal.x,
            normal.y,
            frame.point.x - s * tangent.x,
            frame.point.y - s * tangent.y,
        ])
    }

    /// The point of the subpath at the arc length `p.x`, offset by `p.y`
    /// along the normal there.
    ///
    /// This maps a point from the coordinates of a line of text onto the
    /// subpath: a point of the baseline, where `p.y` is zero, to the point
    /// of the subpath at that distance along it, and a line across the
    /// baseline to a line along the normal. The normal is the tangent turned
    /// by a quarter turn from the positive x axis toward the positive y
    /// axis.
    ///
    /// Use [`map_control_points`] to map a path.
    ///
    /// [`map_control_points`]: crate::map_control_points
    pub fn offset_point(&self, p: Point) -> Point {
        let frame = self.frame(p.x);
        frame.point + p.y * frame.normal()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{BezPath, ParamCurveArclen, Rect, Shape};

    fn assert_near(a: Point, b: Point, epsilon: f64) {
        assert!((a - b).hypot() <= epsilon, "{a:?} != {b:?}");
    }

    fn polyline(points: &[(f64, f64)]) -> BezPath {
        let mut path = BezPath::new();
        path.move_to(points[0]);
        for p in &points[1..] {
            path.line_to(*p);
        }
        path
    }

    /// An open path of a cubic, a line, a quadratic and a cubic, with
    /// corners between them.
    fn mixed_path() -> BezPath {
        let mut path = BezPath::new();
        path.move_to((0.0, 0.0));
        path.curve_to((30.0, -40.0), (70.0, 50.0), (100.0, 0.0));
        path.line_to((140.0, 30.0));
        path.quad_to((180.0, 60.0), (200.0, -10.0));
        path.curve_to((210.0, -60.0), (120.0, -80.0), (150.0, -120.0));
        path
    }

    fn measure_of(path: &BezPath, tolerance: f64) -> PathMeasure {
        let mut measures = PathMeasure::from_path(path, tolerance);
        let measure = measures.next().expect("the path has a subpath with length");
        assert!(measures.next().is_none());
        measure
    }

    /// The point and the unit tangent of `path` at the arc length `s`, by
    /// the arc length methods of its segments.
    fn reference(path: &BezPath, s: f64) -> (Point, Vec2) {
        let mut start = 0.0;
        let mut last = None;
        for seg in path.segments() {
            let len = seg.arclen(1e-13);
            last = Some(seg);
            if s <= start + len {
                break;
            }
            start += len;
        }
        let seg = last.unwrap();
        let t = seg.inv_arclen((s - start).max(0.0), 1e-13);
        let d = match seg {
            PathSeg::Line(line) => line.p1 - line.p0,
            PathSeg::Quad(quad) => quad.deriv().eval(t).to_vec2(),
            PathSeg::Cubic(cubic) => cubic.deriv().eval(t).to_vec2(),
        };
        (seg.eval(t), d.normalize())
    }

    /// The unit tangent of a measure at the arc length `s`.
    fn tangent(measure: &PathMeasure, s: f64) -> Vec2 {
        let [a, b, ..] = measure.placement(s).as_coeffs();
        Vec2::new(a, b)
    }

    #[test]
    fn one_measure_for_each_subpath_with_length() {
        let mut path = BezPath::new();
        // A point, and a subpath whose segments have no length.
        path.move_to((5.0, 5.0));
        path.move_to((1.0, 2.0));
        path.line_to((1.0, 2.0));
        path.curve_to((1.0, 2.0), (1.0, 2.0), (1.0, 2.0));
        path.close_path();
        // An open subpath.
        path.move_to((0.0, 0.0));
        path.line_to((30.0, 40.0));
        path.line_to((30.0, 40.0));
        // A closed one, whose closing line has length.
        path.move_to((10.0, 0.0));
        path.line_to((20.0, 0.0));
        path.line_to((20.0, 10.0));
        path.close_path();
        // One that begins where the last one did.
        path.line_to((10.0, -7.0));
        // A point at the end.
        path.move_to((3.0, 3.0));

        let measures: Vec<PathMeasure> = PathMeasure::from_path(&path, 1e-9).collect();
        assert_eq!(measures.len(), 3);
        assert_eq!(measures[0].length(), 50.0);
        assert!(!measures[0].is_closed());
        assert!((measures[1].length() - (20.0 + 200.0_f64.sqrt())).abs() < 1e-12);
        assert!(measures[1].is_closed());
        assert_eq!(measures[2].length(), 7.0);
        assert!(!measures[2].is_closed());
        assert_near(
            measures[2].offset_point(Point::new(7.0, 0.0)),
            Point::new(10.0, -7.0),
            1e-12,
        );

        assert_eq!(PathMeasure::from_path(BezPath::new(), 0.1).count(), 0);
        assert_eq!(PathMeasure::from_path([PathEl::ClosePath], 0.1).count(), 0);
        // A path that does not begin with a `MoveTo` begins at the end of
        // its first element.
        let els = [
            PathEl::LineTo((1.0, 1.0).into()),
            PathEl::LineTo((4.0, 5.0).into()),
        ];
        let measures: Vec<PathMeasure> = PathMeasure::from_path(els, 0.1).collect();
        assert_eq!(measures.len(), 1);
        assert_eq!(measures[0].length(), 5.0);
    }

    #[test]
    fn measure_is_parametrized_by_arc_length() {
        let path = mixed_path();
        let exact: f64 = path.segments().map(|seg| seg.arclen(1e-13)).sum();
        let measure = measure_of(&path, 1e-9);
        assert!((measure.length() - exact).abs() < 1e-9);
        for i in 0..=400 {
            // Offset from the knots, where the tangent is that of one side.
            let s = (i as f64 + 0.37) / 401.0 * exact;
            let (point, direction) = reference(&path, s);
            assert_near(measure.offset_point(Point::new(s, 0.0)), point, 1e-8);
            assert!((tangent(&measure, s) - direction).hypot() < 1e-7, "{s}");
            let normal = direction.turn_90();
            assert_near(
                measure.offset_point(Point::new(s, -12.5)),
                point - 12.5 * normal,
                1e-5,
            );
        }
    }

    #[test]
    fn arc_length_is_within_tolerance() {
        let mut wiggle = BezPath::new();
        wiggle.move_to((0.0, 0.0));
        wiggle.curve_to((300.0, 200.0), (-200.0, 200.0), (100.0, 0.0));
        // A cubic with a cusp, and one with a sharp turn.
        wiggle.curve_to((300.0, -200.0), (100.0, -200.0), (300.0, 0.0));
        wiggle.curve_to((499.0, 200.0), (301.0, 200.0), (500.0, 0.0));
        wiggle.quad_to((600.0, -300.0), (610.0, 0.0));
        for path in [mixed_path(), wiggle] {
            let exact: f64 = path.segments().map(|seg| seg.arclen(1e-13)).sum();
            let mut knots = Vec::new();
            for tolerance in [10.0, 0.1, 1e-3, 1e-6] {
                let measure = measure_of(&path, tolerance);
                let error = (measure.length() - exact).abs();
                assert!(error <= tolerance, "{error} > {tolerance}");
                for i in 0..=100 {
                    let s = i as f64 / 100.0 * exact;
                    let (point, _) = reference(&path, s);
                    assert_near(measure.offset_point(Point::new(s, 0.0)), point, tolerance);
                }
                // A smaller tolerance takes a finer table.
                let count: usize = measure
                    .spans
                    .iter()
                    .map(|span| match &span.kind {
                        SpanKind::Cubic(cubic) => cubic.table.len(),
                        _ => 0,
                    })
                    .sum();
                knots.push(count);
            }
            assert!(knots.is_sorted(), "{knots:?}");
            assert!(knots[3] > knots[0], "{knots:?}");
        }
    }

    #[test]
    fn point_is_a_continuous_function_of_arc_length() {
        // At a coarse tolerance as well, the point does not jump at a knot
        // of the table: it moves by about the arc length.
        let path = mixed_path();
        for tolerance in [1.0, 1e-9] {
            let measure = measure_of(&path, tolerance);
            let n = 20_000;
            let step = measure.length() / n as f64;
            let mut last = measure.offset_point(Point::ZERO);
            for i in 1..=n {
                let p = measure.offset_point(Point::new(i as f64 * step, 0.0));
                let moved = (p - last).hypot();
                assert!(moved <= 1.5 * step, "{moved} > {step}");
                last = p;
            }
        }
    }

    #[test]
    fn placement_is_rigid_and_agrees_to_first_order() {
        let path = mixed_path();
        let measure = measure_of(&path, 1e-9);
        for i in 0..50 {
            let s = (i as f64 + 0.41) / 50.0 * measure.length();
            let placement = measure.placement(s);
            let [a, b, c, d, _, _] = placement.as_coeffs();
            assert!((a * a + b * b - 1.0).abs() < 1e-12);
            assert!((a * c + b * d).abs() < 1e-12);
            assert!((a * d - b * c - 1.0).abs() < 1e-12);
            let at = Point::new(s, 0.0);
            assert_near(placement * at, measure.offset_point(at), 1e-9);
            // The derivative of the map along each axis.
            let h = 1e-5;
            for v in [Vec2::new(1.0, 0.0), Vec2::new(0.0, 1.0)] {
                let map = (measure.offset_point(at + h * v) - measure.offset_point(at - h * v))
                    / (2.0 * h);
                let rigid = (placement * (at + h * v) - placement * (at - h * v)) / (2.0 * h);
                assert!((map - rigid).hypot() < 1e-6, "{map:?} != {rigid:?}");
            }
        }
        // A measure along the x axis is the identity.
        let axis = measure_of_line((0.0, 0.0), (10.0, 0.0));
        for s in [-3.0, 0.0, 4.0, 25.0] {
            assert_eq!(axis.placement(s), Affine::IDENTITY);
            assert_eq!(axis.offset_point(Point::new(s, 2.5)), Point::new(s, 2.5));
        }
    }

    fn measure_of_line(p0: (f64, f64), p1: (f64, f64)) -> PathMeasure {
        measure_of(&polyline(&[p0, p1]), 1e-9)
    }

    #[test]
    fn open_measure_continues_straight() {
        let c = CubicBez::new((0.0, 0.0), (0.0, 50.0), (50.0, 100.0), (100.0, 100.0));
        let mut path = BezPath::new();
        path.move_to(c.p0);
        path.curve_to(c.p1, c.p2, c.p3);
        let measure = measure_of(&path, 1e-9);
        let len = measure.length();
        // Before the start along the tangent there, which points along the
        // positive y axis, and beyond the end along the positive x axis.
        assert_near(
            measure.offset_point(Point::new(-30.0, 0.0)),
            Point::new(0.0, -30.0),
            1e-9,
        );
        assert_near(
            measure.offset_point(Point::new(-30.0, 4.0)),
            Point::new(-4.0, -30.0),
            1e-9,
        );
        assert_near(
            measure.offset_point(Point::new(len + 30.0, 0.0)),
            Point::new(130.0, 100.0),
            1e-9,
        );
        assert_near(
            measure.offset_point(Point::new(len + 30.0, 4.0)),
            Point::new(130.0, 104.0),
            1e-9,
        );
        assert_near(
            measure.placement(len + 30.0) * Point::new(len + 31.0, 4.0),
            Point::new(131.0, 104.0),
            1e-9,
        );
        // The map is continuous at both ends.
        for s in [0.0, len] {
            let before = measure.offset_point(Point::new(s - 1e-9, 7.0));
            let after = measure.offset_point(Point::new(s + 1e-9, 7.0));
            assert_near(before, after, 1e-8);
        }
    }

    #[test]
    fn closed_measure_is_traversed_again() {
        let mut path = mixed_path();
        path.close_path();
        let measure = measure_of(&path, 1e-9);
        assert!(measure.is_closed());
        let len = measure.length();
        for i in 0..40 {
            let s = (i as f64 + 0.3) / 40.0 * len;
            let p = measure.offset_point(Point::new(s, -6.0));
            for laps in [-2.0, -1.0, 1.0, 3.0] {
                assert_near(
                    measure.offset_point(Point::new(s + laps * len, -6.0)),
                    p,
                    1e-7,
                );
            }
        }
        // The start is the end.
        assert_near(
            measure.offset_point(Point::new(len, 0.0)),
            Point::new(0.0, 0.0),
            1e-9,
        );
        assert_near(
            measure.offset_point(Point::new(-1e-9, 0.0)),
            Point::new(0.0, 0.0),
            1e-8,
        );
    }

    #[test]
    fn corner_is_on_the_side_that_follows() {
        let measure = measure_of(&polyline(&[(0.0, 0.0), (100.0, 0.0), (100.0, 100.0)]), 1e-9);
        // The normal of the second line points along the negative x axis.
        assert_near(
            measure.offset_point(Point::new(100.0, -10.0)),
            Point::new(110.0, 0.0),
            1e-12,
        );
        assert_near(
            measure.offset_point(Point::new(100.0 - 1e-9, -10.0)),
            Point::new(100.0, -10.0),
            1e-8,
        );
        assert_eq!(tangent(&measure, 100.0), Vec2::new(0.0, 1.0));
        assert_eq!(tangent(&measure, 99.0), Vec2::new(1.0, 0.0));
        // The end of an open subpath is on its last span.
        assert_eq!(tangent(&measure, 200.0), Vec2::new(0.0, 1.0));
    }

    #[test]
    fn circle_is_exact() {
        let circle = Circle::new((30.0, -20.0), 80.0);
        let measure = PathMeasure::circle(circle, 0.5);
        assert!(measure.is_closed());
        assert_eq!(measure.length(), core::f64::consts::TAU * 80.0);
        for i in -50..150 {
            let s = i as f64 * 7.3;
            let angle = 0.5 + s / 80.0;
            for y in [-15.0, 0.0, 15.0, 100.0] {
                // Negative `y` is outside of the circle.
                let expected = circle.center + (80.0 - y) * Vec2::from_angle(angle);
                assert_near(measure.offset_point(Point::new(s, y)), expected, 1e-9);
            }
            let direction = Vec2::from_angle(angle + core::f64::consts::FRAC_PI_2);
            assert!((tangent(&measure, s) - direction).hypot() < 1e-12);
        }

        // Traveling the other way, it is inside.
        let reversed = measure.reversed();
        assert!(reversed.is_closed());
        assert_eq!(reversed.length(), measure.length());
        for s in [-40.0, 0.0, 12.0, 300.0] {
            let expected = circle.center + (80.0 + 15.0) * Vec2::from_angle(0.5 - s / 80.0);
            assert_near(reversed.offset_point(Point::new(s, 15.0)), expected, 1e-9);
        }

        // The measure of the path of the circle is close to it.
        let approximate = measure_of(&circle.to_path(1e-6), 1e-9);
        assert!((approximate.length() - measure.length()).abs() < 1e-3);
    }

    #[test]
    fn reversed_is_the_same_curve() {
        let open = mixed_path();
        let mut closed = mixed_path();
        closed.close_path();
        for path in [open, closed] {
            let measure = measure_of(&path, 1e-9);
            let reversed = measure.reversed();
            assert_eq!(reversed.length(), measure.length());
            assert_eq!(reversed.is_closed(), measure.is_closed());
            let len = measure.length();
            // Arc lengths before the start and beyond the end as well.
            for i in -10..60 {
                let s = (i as f64 + 0.29) / 50.0 * len;
                for y in [0.0, 9.0] {
                    assert_near(
                        reversed.offset_point(Point::new(s, y)),
                        measure.offset_point(Point::new(len - s, -y)),
                        1e-7,
                    );
                }
            }
            let twice = reversed.reversed();
            for i in 0..20 {
                let p = Point::new((i as f64 + 0.5) / 20.0 * len, 3.0);
                assert_near(twice.offset_point(p), measure.offset_point(p), 1e-9);
            }
        }
    }

    #[test]
    fn straight_cubics_are_lines() {
        // The cubic that `PathSeg::to_cubic` makes of a line has handles of
        // zero length, and its speed is far from constant.
        let mut path = BezPath::new();
        path.move_to((0.0, 0.0));
        path.curve_to((0.0, 0.0), (30.0, 40.0), (30.0, 40.0));
        path.curve_to((40.0, 40.0), (70.0, 40.0), (90.0, 40.0));
        let measure = measure_of(&path, 1e-3);
        assert!(
            measure
                .spans
                .iter()
                .all(|span| matches!(span.kind, SpanKind::Line(_)))
        );
        assert_eq!(measure.length(), 110.0);
        assert_near(
            measure.offset_point(Point::new(25.0, 0.0)),
            Point::new(15.0, 20.0),
            1e-12,
        );
        assert_near(
            measure.offset_point(Point::new(80.0, -1.0)),
            Point::new(60.0, 39.0),
            1e-12,
        );
        // One that turns back on itself is not a line.
        let mut back = BezPath::new();
        back.move_to((0.0, 0.0));
        back.curve_to((60.0, 0.0), (-30.0, 0.0), (30.0, 0.0));
        let measure = measure_of(&back, 1e-6);
        assert!(measure.length() > 40.0);
    }

    #[test]
    fn degenerate_input_is_survived() {
        // Cubics whose handles have zero length, so that the derivative
        // vanishes at an end, and cubics with a cusp, where it vanishes in
        // between.
        let cubics = [
            CubicBez::new((0.0, 0.0), (0.0, 0.0), (100.0, 0.0), (100.0, 50.0)),
            CubicBez::new((0.0, 0.0), (100.0, 0.0), (100.0, 50.0), (100.0, 50.0)),
            CubicBez::new((0.0, 0.0), (0.0, 0.0), (0.0, 0.0), (100.0, 50.0)),
            CubicBez::new((0.0, 0.0), (0.0, 0.0), (100.0, 50.0), (100.0, 50.0)),
            CubicBez::new((0.0, 0.0), (200.0, 200.0), (0.0, 200.0), (200.0, 0.0)),
            CubicBez::new((0.0, 0.0), (100.0, 100.0), (100.0, 100.0), (0.0, 0.0)),
        ];
        for c in cubics {
            let mut path = BezPath::new();
            path.move_to(c.p0);
            path.curve_to(c.p1, c.p2, c.p3);
            let exact = c.arclen(1e-12);
            for tolerance in [1e-3, 0.0, -1.0, f64::NAN, f64::INFINITY] {
                let measure = measure_of(&path, tolerance);
                let bound = if tolerance > 0.0 { tolerance } else { 1e-9 };
                if bound.is_finite() {
                    let error = (measure.length() - exact).abs();
                    assert!(error <= bound, "{error} for {c:?} at {tolerance}");
                }
                for i in -5..=25 {
                    let s = i as f64 / 20.0 * measure.length();
                    let p = measure.offset_point(Point::new(s, 5.0));
                    assert!(p.is_finite(), "{c:?} at {s}");
                    let t = tangent(&measure, s);
                    assert!((t.hypot() - 1.0).abs() < 1e-12, "{c:?} at {s}");
                    if bound.is_finite() && (0..=20).contains(&i) {
                        let on = measure.offset_point(Point::new(s, 0.0));
                        let t = c.inv_arclen(s.min(exact), 1e-12);
                        assert_near(on, c.eval(t), bound.max(1e-6));
                    }
                }
            }
        }

        // Segments that are not finite are left out.
        let mut path = BezPath::new();
        path.move_to((0.0, 0.0));
        path.line_to((10.0, 0.0));
        path.curve_to((20.0, f64::NAN), (30.0, 0.0), (40.0, 0.0));
        path.line_to((f64::INFINITY, 0.0));
        path.quad_to((50.0, f64::INFINITY), (60.0, 0.0));
        path.line_to((60.0, 5.0));
        let measure = measure_of(&path, 0.1);
        assert_eq!(measure.length(), 15.0);
        let mut nan = BezPath::new();
        nan.move_to((0.0, 0.0));
        nan.line_to((f64::NAN, 0.0));
        assert_eq!(PathMeasure::from_path(&nan, 0.1).count(), 0);

        // Arc lengths that are not finite do not panic.
        let open = measure_of(&mixed_path(), 0.1);
        let closed = PathMeasure::from_path(Rect::new(0.0, 0.0, 1.0, 1.0).path_elements(0.1), 0.1)
            .next()
            .unwrap();
        let circle = PathMeasure::circle(Circle::new((0.0, 0.0), 10.0), 0.0);
        for measure in [&open, &closed, &circle] {
            for s in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 1e300, -1e300] {
                let _ = measure.offset_point(Point::new(s, 1.0));
                let _ = measure.placement(s);
            }
            let _ = measure.offset_point(Point::new(1.0, f64::NAN));
        }

        // A circle without a radius is a point.
        let point = PathMeasure::circle(Circle::new((3.0, 4.0), 0.0), 0.0);
        assert_eq!(point.length(), 0.0);
        for s in [-1.0, 0.0, 5.0] {
            assert_near(
                point.offset_point(Point::new(s, 0.0)),
                Point::new(3.0, 4.0),
                0.0,
            );
            assert_near(
                point.offset_point(Point::new(s, -2.0)),
                Point::new(5.0, 4.0),
                1e-12,
            );
        }
        for radius in [f64::NAN, f64::INFINITY, -10.0] {
            let measure = PathMeasure::circle(Circle::new((3.0, 4.0), radius), 0.0);
            let _ = measure.offset_point(Point::new(1.0, 1.0));
            let _ = measure.reversed().placement(-3.0);
        }
        let negative = PathMeasure::circle(Circle::new((0.0, 0.0), -10.0), 0.0);
        assert_near(
            negative.offset_point(Point::new(0.0, 0.0)),
            Point::new(10.0, 0.0),
            1e-12,
        );
    }
}
