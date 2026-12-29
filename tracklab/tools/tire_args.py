"""Shared research tire model command-line options."""

from dataclasses import replace


def add_arguments(parser):
    law = parser.add_mutually_exclusive_group()
    law.add_argument("--law", choices=("brush", "mf", "dry", "alternate"),
                     help="research forward tire law (default: brush)")
    law.add_argument("--mf", action="store_true", default=None,
                     help="alias for --law mf")
    for name in ("thermal", "effective-radius", "rim"):
        parser.add_argument("--" + name, action="store_true", default=None,
                            help="enable research " + name.replace("-", " "))
    for name, units in (("tire-c", "C"), ("ambient-c", "C"),
                        ("road-c", "C"), ("cold-kpa", "kPa")):
        parser.add_argument("--" + name, type=float, metavar=units,
                            help="research tire input (" + units + ")")


def apply(args, setup):
    law = "mf" if args.mf else args.law
    if law is not None:
        setup = setup.with_law(law)
    names = ("thermal", "effective_radius", "rim", "tire_c", "ambient_c",
             "road_c", "cold_kpa")
    values = {name: getattr(args, name) for name in names
              if getattr(args, name) is not None}
    return replace(setup, **values)


def specified(args):
    names = ("law", "mf", "thermal", "effective_radius", "rim", "tire_c",
             "ambient_c", "road_c", "cold_kpa")
    return any(getattr(args, name) is not None for name in names)


# vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4 tw=79:
