#include "powerLossAdjointOutletPressureFvPatchScalarField.H"
#include "addToRunTimeSelectionTable.H"
#include "fvPatchMapper.H"
#include "volFields.H"
#include "surfaceFields.H"
#include "IOdictionary.H"

Foam::powerLossAdjointOutletPressureFvPatchScalarField::
powerLossAdjointOutletPressureFvPatchScalarField
(
    const fvPatch& p,
    const DimensionedField<scalar, volMesh>& iF
)
:
    fixedValueFvPatchScalarField(p, iF)
{}

Foam::powerLossAdjointOutletPressureFvPatchScalarField::
powerLossAdjointOutletPressureFvPatchScalarField
(
    const powerLossAdjointOutletPressureFvPatchScalarField& ptf,
    const fvPatch& p,
    const DimensionedField<scalar, volMesh>& iF,
    const fvPatchFieldMapper& mapper
)
:
    fixedValueFvPatchScalarField(ptf, p, iF, mapper)
{}

Foam::powerLossAdjointOutletPressureFvPatchScalarField::
powerLossAdjointOutletPressureFvPatchScalarField
(
    const fvPatch& p,
    const DimensionedField<scalar, volMesh>& iF,
    const dictionary& dict
)
:
    fixedValueFvPatchScalarField(p, iF, dict)
{}

Foam::powerLossAdjointOutletPressureFvPatchScalarField::
powerLossAdjointOutletPressureFvPatchScalarField
(
    const powerLossAdjointOutletPressureFvPatchScalarField& tppsf,
    const DimensionedField<scalar, volMesh>& iF
)
:
    fixedValueFvPatchScalarField(tppsf, iF)
{}

void Foam::powerLossAdjointOutletPressureFvPatchScalarField::updateCoeffs()
{
    if (updated())
    {
        return;
    }

    const auto& Up = patch().lookupPatchField<volVectorField>("U");
    const auto& Uap = patch().lookupPatchField<volVectorField>("Ua");
    const auto& transportProps =
        db().lookupObject<IOdictionary>("transportProperties");
    const scalar nu =
        dimensionedScalar("nu", dimViscosity, transportProps).value();
    const vectorField nf(patch().nf());

    const scalarField Un(Up & nf);
    const scalarField Uan(Uap & nf);

    // Unshifted Othmer (2008) / OpenFOAM ATCstandard outlet pressure BC for power loss:
    // q_a = Un * Uan + nu * d(Uan)/dn - Un^2 - 0.5 * |U|^2
    const scalarField target
    (
        Un*Uan + nu*(Uap.snGrad() & nf) - sqr(Un) - 0.5*magSqr(Up)
    );
    operator==(0.3*target + 0.7*(*this));

    fixedValueFvPatchScalarField::updateCoeffs();
}

void Foam::powerLossAdjointOutletPressureFvPatchScalarField::write(Ostream& os) const
{
    fvPatchField<scalar>::write(os);
    fvPatchField<scalar>::writeValueEntry(os);
}

namespace Foam
{
    makePatchTypeField
    (
        fvPatchScalarField,
        powerLossAdjointOutletPressureFvPatchScalarField
    );
}
