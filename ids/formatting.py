def percent(value):
    """Format a score as a percentage, using N/A for an undefined score."""
    # A score of zero is a valid result.
    return "N/A" if value is None else f"{value:.2%}"


def thousands(value):
    """Format a count with thousands separators."""
    return f"{value:,}"
