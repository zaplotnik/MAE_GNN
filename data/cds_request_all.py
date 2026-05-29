import cdsapi
  
dataset = "reanalysis-era5-pressure-levels-monthly-means"
request = {
    "product_type": ["monthly_averaged_reanalysis_by_hour_of_day"],
    "variable": ["geopotential","u_component_of_wind","v_component_of_wind","temperature","specific_humidity"],
    "pressure_level": [
        "10", "20", "30",
        "50", "70", "100",
        "150", "200", "250",
        "300", "400", "500",
        "700", "850", "925",
        "1000"
    ],
    "year": [
        "1979", "1980", "1981",
        "1982", "1983", "1984",
        "1985", "1986", "1987",
        "1988", "1989", "1990",
        "1991", "1992", "1993",
        "1994", "1995", "1996",
        "1997", "1998", "1999",
        "2000", "2001", "2002",
        "2003", "2004", "2005",
        "2006", "2007", "2008",
        "2009", "2010", "2011",
        "2012", "2013", "2014",
        "2015", "2016", "2017",
        "2018", "2019", "2020",
        "2021", "2022", "2023",
        "2024", "2025"
    ],
    "month": [
        "01", "02", "03",
        "04", "05", "06",
        "07", "08", "09",
        "10", "11", "12"
    ],
    "time": ["00:00", "12:00"],
    "grid": "N80",
    "data_format": "grib",
    "download_format": "blah.grib"
}

client = cdsapi.Client()
client.retrieve(dataset, request).download()