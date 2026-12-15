# Emissions quota reconciliation

The records describe synthetic training jobs in the CSV layout of eco2ai 0.3.10. Repeated run identifiers represent relaunches. Projects can change owners during the period; the policy assigns emissions at each row's start time. A solution must join the time-versioned ownership records, accumulate each team's emissions in order, and compare the start of each run with the completion of the crossing row.
