import lseg.data as ld

ld.open_session()

df_eur = ld.get_history(
    universe=["UROc1", "UROc2", "6Ec1", "6Ec2"],
    fields=["SETTLE", "ACVOL_UNS"],
    start="1998-01-01",
    end="2026-06-30",
)
print(df_eur.notna().sum())

ld.close_session()