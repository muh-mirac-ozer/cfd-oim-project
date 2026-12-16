#ifndef powerLossAdjointOutletPressureFvPatchScalarField_H
#define powerLossAdjointOutletPressureFvPatchScalarField_H

#include "fixedValueFvPatchFields.H"

namespace Foam
{

class powerLossAdjointOutletPressureFvPatchScalarField
:
    public fixedValueFvPatchScalarField
{
public:

    TypeName("powerLossAdjointOutletPressure");

    powerLossAdjointOutletPressureFvPatchScalarField
    (
        const fvPatch&,
        const DimensionedField<scalar, volMesh>&
    );

    powerLossAdjointOutletPressureFvPatchScalarField
    (
        const fvPatch&,
        const DimensionedField<scalar, volMesh>&,
        const dictionary&
    );

    powerLossAdjointOutletPressureFvPatchScalarField
    (
        const powerLossAdjointOutletPressureFvPatchScalarField&,
        const fvPatch&,
        const DimensionedField<scalar, volMesh>&,
        const fvPatchFieldMapper&
    );

    powerLossAdjointOutletPressureFvPatchScalarField
    (
        const powerLossAdjointOutletPressureFvPatchScalarField&,
        const DimensionedField<scalar, volMesh>&
    );

    virtual tmp<fvPatchField<scalar>> clone() const
    {
        return fvPatchField<scalar>::Clone(*this);
    }

    virtual tmp<fvPatchField<scalar>> clone
    (
        const DimensionedField<scalar, volMesh>& iF
    ) const
    {
        return fvPatchField<scalar>::Clone(*this, iF);
    }

    virtual void updateCoeffs();

    virtual void write(Ostream&) const;
};

} // End namespace Foam

#endif
