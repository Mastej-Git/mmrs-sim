import HorizonTransport

namespace HorizonTransport

private def acq (s : Rat) (ids : List String := []) (target : Bool := true) : Acquisition :=
  ⟨s, ids, target⟩

-- The stock loop accepts a horizon exactly at the tolerance-adjusted threshold.
example : restore (.finite (9/10)) ["occupied"] [acq (9/10) ["occupied"] false] =
    some [acq (9/10) ["occupied"] false] := by decide +kernel
example : restore .routeEnd ["occupied"] [acq 2 [], acq 4 ["occupied"]] = none := by decide +kernel
example : restore .routeEnd [] [acq 2 [] false] = none := by decide +kernel
example : restore .routeEnd [] [acq 2, acq 4] = some [] := by decide +kernel

end HorizonTransport
