"""
costcomp_measure_costs.py -- published, measure-level N2O abatement costs,
stored EXACTLY as each source reports them, for costcomp_part_c.py.

Every entry carries: the value(s) as printed, the unit, the GWP100 the study
used to form CO2e (needed only to DECODE its own $/tCO2e back to $/t N2O --
this is undoing the study's unit, not adopting GWP100 as our metric), the
currency and price year, and where in the source the number is.

Nothing here is estimated. A measure a source discusses without a cost is in
UNCOSTED, not given a number. Costs given only per ha / per kg N / per animal
are NOT converted (that needs emission-factor assumptions) -- they appear
only where the source itself also gives a per-CO2e or per-N2O figure.

Compiled 2026-11-13 from (local PDF or open-access full text unless noted):
  [GNOA]  UNEP & FAO (2024) Global Nitrous Oxide Assessment, Ch. 5 and
          Table 5.1 (PDF pp. 68-81 = printed pp. 134-161).
  [W18]   Winiwarter, Hoglund-Isaksson, Klimont, Schoepp & Amann (2018)
          Environ. Res. Lett. 13:014011, Table 1 (GAINS). Read via publisher
          summary -- re-check quotes against the PDF before submission.
  [DW23]  Davidson & Winiwarter (2023) Nature Climate Change 13:599
          (accepted manuscript); its cost figure is EPA 2019's.
  [VM24]  Val Martin, Weber, Keeble, Abraham & Beerling (2024) npj Clim.
          Atmos. Sci. 7, doi:10.1038/s41612-024-00678-2 -- the source of the
          "$70-113/tCO2e" nitrification-inhibitor figure (per-ha cost from
          MacLeod et al. 2015, OECD Food, Agriculture and Fisheries Paper 89).
  [Gu23]  Gu et al. (2023) Nature 613:77 -- totals only, all N pollution,
          constant 2017 USD; the per-t-N2O figure is GNOA's derivation.
  [Xu24]  China N2O MACC as restated in GNOA p.75 (text cites Xu et al. 2024;
          Fig. 5.5 caption says Gu et al. 2024 -- GNOA is inconsistent).
"""

# unit codes understood by costcomp_part_c.to_usd2024_per_tn2o
USD_T_N2O, EUR_T_N2O, USD_T_CO2E, EUR_T_CO2E = "USD/tN2O", "EUR/tN2O", "USD/tCO2e", "EUR/tCO2e"

MEASURES = [
    # ---------------- industrial ----------------
    dict(measure="Adipic acid: catalytic/thermal reduction", sector="Industrial", low=0.2, high=0.2,
         unit=EUR_T_CO2E, gwp=298, currency="EUR", price_year=2017,
         price_year_note="not stated; W18 cites early-2017 urea prices -> 2017 taken",
         efficiency="95%", source="[W18] Table 1", confidence="full text via summariser"),
    dict(measure="Adipic acid: twin reduction device", sector="Industrial", low=4.0, high=4.0,
         unit=EUR_T_CO2E, gwp=298, currency="EUR", price_year=2017,
         price_year_note="as above", efficiency="99%", source="[W18] Table 1", confidence="full text via summariser"),
    dict(measure="Nitric acid: catalytic reduction / BAT", sector="Industrial", low=0.5, high=0.6,
         unit=EUR_T_CO2E, gwp=298, currency="EUR", price_year=2017,
         price_year_note="as above", efficiency="80-94%", source="[W18] Table 1", confidence="full text via summariser"),
    dict(measure="Adipic + nitric acid, all existing tech (EPA MACC)", sector="Industrial", low=0.0, high=20.0,
         unit=USD_T_CO2E, gwp=298, currency="USD", price_year=2017,
         price_year_note="2017 USD (GNOA Fig 5.1 note)", efficiency="80% of global potential",
         source="[GNOA] p.70 / [DW23], citing US EPA 2019", confidence="secondary"),
    dict(measure="Adipic + nitric acid, sector range", sector="Industrial", low=1600.0, high=6000.0,
         unit=USD_T_N2O, gwp=None, currency="USD", price_year=2017,
         price_year_note="Table 5.1 states no year; its source is EPA 2019 (2017 USD)",
         efficiency="0.42-0.60 Mt N2O/yr", source="[GNOA] Table 5.1", confidence="full text read"),
    dict(measure="Fluidised-bed combustion modification", sector="Energy", low=16.0, high=16.0,
         unit=EUR_T_CO2E, gwp=298, currency="EUR", price_year=2017,
         price_year_note="as [W18] above", efficiency="80%", source="[W18] Table 1", confidence="full text via summariser"),
    # ---------------- wastewater ----------------
    dict(measure="Wastewater process optimisation", sector="Wastewater", low=0.0, high=0.0,
         unit=EUR_T_CO2E, gwp=298, currency="EUR", price_year=2017,
         price_year_note="as [W18] above", efficiency="40%", source="[W18] Table 1; [GNOA] p.80",
         confidence="full text via summariser"),
    dict(measure="Wastewater, sector", sector="Wastewater", low=5500.0, high=5500.0,
         unit=USD_T_N2O, gwp=None, currency="USD", price_year=None,
         price_year_note="not stated", efficiency="0.23-0.43 Mt N2O/yr", source="[GNOA] Table 5.1",
         confidence="full text read"),
    # ---------------- cropland ----------------
    dict(measure="Nitrification inhibitors, global deployment", sector="Cropland", low=70.0, high=113.0,
         unit=USD_T_CO2E, gwp=273, currency="USD", price_year=None,
         price_year_note="not stated (per-ha cost from MacLeod et al. 2015)", efficiency="50% soil N2O assumed",
         source="[VM24] Discussion + Methods", confidence="full text read"),
    dict(measure="Nitrification/urease inhibitors (GAINS)", sector="Cropland", low=51.0, high=101.0,
         unit=EUR_T_CO2E, gwp=298, currency="EUR", price_year=2017,
         price_year_note="as [W18] above", efficiency="34-38%", source="[W18] Table 1; [GNOA] p.74",
         confidence="full text via summariser"),
    dict(measure="Variable-rate fertiliser technology (GAINS)", sector="Cropland", low=5.0, high=94.0,
         unit=EUR_T_CO2E, gwp=298, currency="EUR", price_year=2017,
         price_year_note="as [W18] above", efficiency="19-24%", source="[W18] Table 1; [GNOA] p.74",
         confidence="full text via summariser"),
    dict(measure="Precision farming (GAINS)", sector="Cropland", low=775.0, high=1600.0,
         unit=EUR_T_CO2E, gwp=298, currency="EUR", price_year=2017,
         price_year_note="as [W18] above", efficiency="36-40%", source="[W18] Table 1; [GNOA] p.74",
         confidence="full text via summariser"),
    dict(measure="Abandon farmed organic soils (GAINS)", sector="Cropland", low=174.0, high=174.0,
         unit=EUR_T_CO2E, gwp=298, currency="EUR", price_year=2017,
         price_year_note="as [W18] above", efficiency="92%", source="[W18] Table 1", confidence="full text via summariser"),
    dict(measure="11-measure cropland package, net (Gu 2023 via GNOA)", sector="Cropland", low=6300.0, high=11000.0,
         unit=USD_T_N2O, gwp=None, currency="USD", price_year=2017,
         price_year_note="Gu reports constant 2017 USD; per-t figure is GNOA's (assumes ~3 Mt N2O abated); "
                         "low = net, high = gross", efficiency="32% of total Nr losses",
         source="[GNOA] p.73 deriving from [Gu23]", confidence="GNOA derivation"),
    dict(measure="Fertiliser optimisation (IMAGE)", sector="Cropland", low=15000.0, high=15000.0,
         unit=USD_T_N2O, gwp=None, currency="USD", price_year=2010,
         price_year_note="'in 2010 US dollars' (GNOA)", efficiency="max 47% by 2050",
         source="[GNOA] p.73 citing Harmsen et al. 2019", confidence="secondary"),
    dict(measure="Enhanced-efficiency fertiliser, US (USDA MACC)", sector="Cropland", low=30000.0, high=None,
         unit=USD_T_N2O, gwp=None, currency="USD", price_year=2020,
         price_year_note="2020 USD (GNOA Fig 5.4 axis); LOWER BOUND ('>USD 30,000') without yield boost",
         efficiency="max 43 kt N2O/yr", source="[GNOA] Box 5.1 citing Jaglo et al. 2023", confidence="secondary"),
    dict(measure="4R fertilisation, China MACC", sector="Cropland", low=49000.0, high=49000.0,
         unit=USD_T_N2O, gwp=None, currency="USD", price_year=2020,
         price_year_note="2020 (year of the curve)", efficiency="18% of China's potential",
         source="[GNOA] p.75 citing [Xu24]", confidence="secondary"),
    dict(measure="Soil/crop management, China MACC", sector="Cropland", low=16400.0, high=16400.0,
         unit=USD_T_N2O, gwp=None, currency="USD", price_year=2020, price_year_note="2020",
         efficiency="5% of potential", source="[GNOA] p.75 citing [Xu24]", confidence="secondary"),
    dict(measure="Croplands & grasslands, sector", sector="Cropland", low=6300.0, high=49000.0,
         unit=USD_T_N2O, gwp=None, currency="USD", price_year=None, price_year_note="not stated",
         efficiency="3.05-5.11 Mt N2O/yr", source="[GNOA] Table 5.1", confidence="full text read"),
    # ---------------- livestock / manure ----------------
    dict(measure="Livestock diet + housing + manure storage (IMAGE)", sector="Livestock", low=17600.0, high=17600.0,
         unit=USD_T_N2O, gwp=None, currency="USD", price_year=None,
         price_year_note="not stated (cited source Harmsen 2019 uses 2010 USD; not assumed)",
         efficiency="1.6 Mt N2O/yr", source="[GNOA] p.78 citing Harmsen et al. 2019", confidence="secondary"),
    dict(measure="Manure management, China MACC", sector="Livestock", low=30000.0, high=30000.0,
         unit=USD_T_N2O, gwp=None, currency="USD", price_year=2020, price_year_note="2020",
         efficiency="14% of potential", source="[GNOA] p.75/78 citing [Xu24]", confidence="secondary"),
    dict(measure="Grazing management, China MACC", sector="Livestock", low=78600.0, high=78600.0,
         unit=USD_T_N2O, gwp=None, currency="USD", price_year=2020, price_year_note="2020",
         efficiency="--", source="[GNOA] p.75 citing [Xu24]", confidence="secondary"),
    dict(measure="Inhibitors for grazing cattle (GAINS)", sector="Livestock", low=298.0, high=298.0,
         unit=EUR_T_CO2E, gwp=298, currency="EUR", price_year=2017,
         price_year_note="as [W18] above", efficiency="24%", source="[W18] Table 1", confidence="full text via summariser"),
    dict(measure="Livestock & manure, sector", sector="Livestock", low=18000.0, high=30000.0,
         unit=USD_T_N2O, gwp=None, currency="USD", price_year=None, price_year_note="not stated",
         efficiency="0.10-0.32 Mt N2O/yr", source="[GNOA] Table 5.1", confidence="full text read"),
]

UNCOSTED = [
    ("Cui et al. 2024, One Earth", "all measures -- potentials only (0.7 Tg N2O-N/yr; EEF 24-42%, NI 38%); "
     "the paper says cost-benefit analyses 'should be conducted'"),
    ("Grados et al. 2022, ERL", "efficiencies only, second-order meta-analysis of 27 meta-analyses (1,119 studies): "
     "NI -44.1%, NI+UI -49.4%, controlled release -33.0%, rate optimisation -31.2%, cover crops +36.7%"),
    ("Hou et al. 2015, GCB (abstract only)", "manure-chain measures; trade-offs (straw cover raises N2O ~100x, "
     "injection +26-199%); no costs"),
    ("Soares et al. 2023, NCA", "NIs in grazing cut EF 56.6% (51.1-61.5%); the 30-60% fertiliser price markup "
     "is a price effect citing IFA 2022, not an abatement cost"),
    ("Winiwarter et al. 2018", "solid -> liquid manure shift: cost 'Not given'"),
    ("GNOA 2024", "aquaculture, urine separation, silvopasture, biochar/inoculants, diet shift, fossil-combustion "
     "N2O (co-benefit of decarbonisation)"),
    ("Davidson & Winiwarter 2023", "N-free adipic acid process change"),
]
