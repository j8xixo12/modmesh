import json
import math
from itertools import combinations
from xml.etree import ElementTree

import pytest

from tracklab.geometry import vehicle_model
from tracklab.hardpoints import coordinates, draw


@pytest.mark.parametrize("profile", ["street", "hybrid", "cup"])
def test_hardpoints_match_independent_input_tables(profile):
    result = coordinates(profile)
    json.dumps(result, allow_nan=False)
    vm = vehicle_model(profile)
    assert result["units"] == "m"
    for axle, source in (("front", vm.raw["front"]),
                         ("rear", vm.raw["rear"])):
        expected = {}
        for name, endpoints in source["links"].items():
            inner = "rack" if "rack" in endpoints else "chassis"
            expected[name + "_inner"] = (endpoints[inner], inner)
            expected[name + "_outer"] = (endpoints["upright"], "upright")
        for name, source_key, body in (
            ("spring_chassis", ("spring", "chassis"), "chassis"),
            ("spring_upright", ("spring", "upright"), "upright"),
            ("arb_pivot", ("arb", "bar_pivot"), "chassis"),
            ("arb_tip", ("arb", "arm_tip"), "bar"),
            ("arb_upright", ("arb", "link_point"), "upright"),
            ("wheel_center", ("wheel", "center"), "wheel"),
        ):
            expected[name] = (source[source_key[0]][source_key[1]], body)
        for side, sign in (("left", 1), ("right", -1)):
            points = result["corners"][axle + "_" + side]
            assert set(points) == set(expected) | {
                "hub_mount_zero", "hub_mount_plus_45_mm"}
            for name, (xyz, body) in expected.items():
                x, y, z = xyz
                global_x = x / 1000 - (vm.wheelbase if axle == "rear" else 0)
                assert points[name]["xyz_m"] == pytest.approx(
                    [global_x, sign * y / 1000, z / 1000])
                assert points[name]["body"] == body
            center = points["wheel_center"]["xyz_m"]
            assert points["hub_mount_zero"]["xyz_m"] == pytest.approx(center)
            axis = source["wheel"]["spin_axis"]
            length = math.sqrt(sum(value ** 2 for value in axis))
            outward = [axis[0], sign * axis[1], axis[2]]
            assert points["hub_mount_plus_45_mm"]["xyz_m"] == pytest.approx(
                [v + 0.045 * a / length for v, a in zip(center, outward)])


def test_hardpoints_draw_and_reject_overwrite(tmp_path):
    pytest.importorskip("matplotlib")
    path = tmp_path / "hardpoints.png"
    draw(path)
    original = path.read_bytes()
    assert original.startswith(b"\x89PNG\r\n\x1a\n")
    with pytest.raises(FileExistsError):
        draw(path, "street")
    assert path.read_bytes() == original


def test_projection_labels_shared_joints_and_links(tmp_path):
    mpl = pytest.importorskip("matplotlib")
    path = tmp_path / "plan.svg"
    with mpl.rc_context({"svg.fonttype": "none"}):
        draw(path)
    root = ElementTree.parse(path).getroot()
    labels = [item.text for item in root.findall(".//{*}text")]
    assert labels.count("1/17") == 4
    assert labels.count("18") == 4
    assert labels.count("8/10") == labels.count("12/14") == 2
    ids = [item.get("id") for item in root.iter()]
    for axle in ("front", "rear"):
        model = getattr(vehicle_model(), axle)
        for view in ("top", "side"):
            for name in (*model.links, "spring", "arb_arm", "arb_link"):
                assert ids.count(f"{axle}-{view}-{name}") == 1


@pytest.mark.parametrize("profile", ["hybrid", "street", "cup"])
def test_projection_labels_leave_the_hardpoints_visible(profile):
    pytest.importorskip("matplotlib")
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from tracklab.hardpoints import _projection

    corners = coordinates(profile)["corners"]
    for axle in ("front", "rear"):
        for view in ("top", "side"):
            fig = Figure(figsize=(5.4, 5.4), layout="constrained")
            canvas = FigureCanvasAgg(fig)
            ax = fig.subplots()
            _projection(ax, corners[axle + "_left"], axle, view)
            canvas.draw()
            boxes = [t.get_bbox_patch().get_window_extent() for t in ax.texts]
            assert not any(a.overlaps(b) for a, b in combinations(boxes, 2))
            for t in ax.texts:
                point = ax.transData.transform(t.xy)
                assert ax.bbox.contains(*point)
                assert not any(box.contains(*point) for box in boxes)


def test_hardpoints_invalid_inputs(tmp_path):
    with pytest.raises(ValueError, match="unknown profile"):
        coordinates("unknown")
    with pytest.raises(ValueError, match="extension"):
        draw(tmp_path / "drawing.invalid")


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
