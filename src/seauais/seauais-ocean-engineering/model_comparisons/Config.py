import numpy as np


class config:

    LAT_MIN = 54.5
    LAT_MAX = 56
    LON_MIN = 13
    LON_MAX = 16
    SOG_MAX = 20

    LAT_RES = 0.01
    LON_RES = 0.01
    SOG_RES = 0.5
    COG_RES = 5

    LAT_EDGES = np.around(np.arange(LAT_MIN, LAT_MAX + (LAT_RES / 10000), LAT_RES), decimals=2)
    LON_EDGES = np.around(np.arange(LON_MIN, LON_MAX + (LON_RES / 10000), LON_RES), decimals=2)
    SOG_EDGES = np.around(np.arange(0, SOG_MAX + (SOG_RES / 10000), SOG_RES), decimals=1)
    COG_EDGES = np.around(np.arange(0, 360 + (COG_RES / 10000), COG_RES), decimals=0)

    # AIS INDEX MEANINGS
    STAT_NAV_STATUSES = [1, 5, 6, 15, 95, 98]
    MOV_NAV_STATUSES = [0, 2, 3, 4, 7, 8, 9, 10, 11, 12, 13, 14, 96, 97, 99]

    SHIPTYPE_FISHING = [30]
    SHIPTYPE_TOWING = [31, 32, 52]
    SHIPTYPE_DREDGING = [33]
    SHIPTYPE_DIVING = [34]
    SHIPTYPE_MILITARY = [35]
    SHIPTYPE_SAILING = [36]
    SHIPTYPE_PLEASURE = [37]
    SHIPTYPE_PILOT = [50]
    SHIPTYPE_RESEARCH = [90]
    SHIPTYPE_HSV = [40, 41, 42, 43, 44, 45, 46, 47, 48, 49]
    SHIPTYPE_PASSENGER = [60, 61, 62, 63, 64, 65, 66, 67, 68, 69]
    SHIPTYPE_CARGO = [70, 71, 72, 73, 74, 75, 76, 77, 78, 79]
    SHIPTYPE_TANKER = [80, 81, 82, 83, 84, 85, 86, 87, 88, 89]

    MAX_SEGMENT_LENGTH = 180


class config_Svalbard:

    # Extract bounds from your polygon
    # POLYGON((17.158265 76.77251,17.158265 79.45649,7.910835 79.45649,7.910835 76.77251,17.158265 76.77251))
    LAT_MIN = 76.5
    LAT_MAX = 79.5
    LON_MIN = 7.5
    LON_MAX = 17.5
    SOG_MAX = 20

    LAT_RES = 0.01
    LON_RES = 0.01
    SOG_RES = 0.5
    COG_RES = 5

    LAT_EDGES = np.around(np.arange(LAT_MIN, LAT_MAX + (LAT_RES / 10000), LAT_RES), decimals=2)
    LON_EDGES = np.around(np.arange(LON_MIN, LON_MAX + (LON_RES / 10000), LON_RES), decimals=2)
    SOG_EDGES = np.around(np.arange(0, SOG_MAX + (SOG_RES / 10000), SOG_RES), decimals=1)
    COG_EDGES = np.around(np.arange(0, 360 + (COG_RES / 10000), COG_RES), decimals=0)

    POLYGON_AREA = "POLYGON((17.158265 76.77251,17.158265 79.45649,7.910835 79.45649,7.910835 76.77251,17.158265 76.77251))"

    MAX_SEGMENT_LENGTH = 180
