#ifndef powerLossAdjointOutletVelocityFvPatchVectorField_H
#define powerLossAdjointOutletVelocityFvPatchVectorField_H

#include "fixedValueFvPatchFields.H"

namespace Foam
{

class powerLossAdjointOutletVelocityFvPatchVectorField
:
    public fixedValueFvPatchVectorField
{
public:

    TypeName("powerLossAdjointOutletVelocity");

    powerLossAdjointOutletVelocityFvPatchVectorField
    (
        const fvPatch&,
        const DimensionedField<vector, volMesh>&
    );

    powerLossAdjointOutletVelocityFvPatchVectorField
    (
        const fvPatch&,
        const DimensionedField<vector, volMesh>&,
        const dictionary&
    );

    powerLossAdjointOutletVelocityFvPatchVectorField
    (
        const powerLossAdjointOutletVelocityFvPatchVectorField&,
        const fvPatch&,
        const DimensionedField<vector, volMesh>&,
        const fvPatchFieldMapper&
    );

    powerLossAdjointOutletVelocityFvPatchVectorField
    (
        const powerLossAdjointOutletVelocityFvPatchVectorField&,
        const DimensionedField<vector, volMesh>&
    );

    virtual tmp<fvPatchField<vector>> clone() const
    {
        return fvPatchField<vector>::Clone(*this);
    }

    virtual tmp<fvPatchField<vector>> clone
    (
        const DimensionedField<vector, volMesh>& iF
    ) const
    {
        return fvPatchField<vector>::Clone(*this, iF);
    }

    virtual void updateCoeffs();

    virtual void write(Ostream&) const;
};

} // End namespace Foam

#endif
