#include "powerLossAdjointOutletVelocityFvPatchVectorField.H"
#include "volFields.H"
#include "addToRunTimeSelectionTable.H"
#include "surfaceFields.H"
#include "fvPatchFieldMapper.H"
#include "IOdictionary.H"

Foam::powerLossAdjointOutletVelocityFvPatchVectorField::
powerLossAdjointOutletVelocityFvPatchVectorField
(
    const fvPatch& p,
    const DimensionedField<vector, volMesh>& iF
)
:
    fixedValueFvPatchVectorField(p, iF)
{}

Foam::powerLossAdjointOutletVelocityFvPatchVectorField::
powerLossAdjointOutletVelocityFvPatchVectorField
(
    const powerLossAdjointOutletVelocityFvPatchVectorField& ptf,
    const fvPatch& p,
    const DimensionedField<vector, volMesh>& iF,
    const fvPatchFieldMapper& mapper
)
:
    fixedValueFvPatchVectorField(ptf, p, iF, mapper)
{}

Foam::powerLossAdjointOutletVelocityFvPatchVectorField::
powerLossAdjointOutletVelocityFvPatchVectorField
(
    const fvPatch& p,
    const DimensionedField<vector, volMesh>& iF,
    const dictionary& dict
)
:
    fixedValueFvPatchVectorField(p, iF, dict)
{}

Foam::powerLossAdjointOutletVelocityFvPatchVectorField::
powerLossAdjointOutletVelocityFvPatchVectorField
(
    const powerLossAdjointOutletVelocityFvPatchVectorField& pivpvf,
    const DimensionedField<vector, volMesh>& iF
)
:
    fixedValueFvPatchVectorField(pivpvf, iF)
{}

void Foam::powerLossAdjointOutletVelocityFvPatchVectorField::updateCoeffs()
{
    if (updated())
    {
        return;
    }

    const auto& Up = patch().lookupPatchField<volVectorField>("U");
    const auto& phiap = patch().lookupPatchField<surfaceScalarField>("phia");
    const auto& transportProps =
        db().lookupObject<IOdictionary>("transportProperties");
    const scalar nu =
        dimensionedScalar("nu", dimViscosity, transportProps).value();

    const vectorField nf(patch().nf());
    const scalarField Un(max(Up & nf, scalar(0)));
    const vectorField Ut(Up - nf*(Up & nf));

    const vectorField UaCell(patchInternalField());
    const vectorField Uan(phiap*patch().Sf()/sqr(patch().magSf()));
    const vectorField UatCell(UaCell - nf*(nf & UaCell));

    const scalarField nuDelta(nu*patch().deltaCoeffs());
    const vectorField Uat((Un*Ut + nuDelta*UatCell)/(Un + nuDelta + SMALL));

    vectorField::operator=(Uan + Uat);

    fixedValueFvPatchVectorField::updateCoeffs();
}

void Foam::powerLossAdjointOutletVelocityFvPatchVectorField::write(Ostream& os) const
{
    fvPatchField<vector>::write(os);
    fvPatchField<vector>::writeValueEntry(os);
}

namespace Foam
{
    makePatchTypeField
    (
        fvPatchVectorField,
        powerLossAdjointOutletVelocityFvPatchVectorField
    );
}
