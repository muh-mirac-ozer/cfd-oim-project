#include "fvCFD.H"
#include "simpleControl.H"
#include "OFstream.H"

int main(int argc, char *argv[])
{
    argList::addNote
    (
        "Steady-state incompressible Brinkman primal + continuous adjoint "
        "solver (Othmer 2008) for power-loss topology optimization."
    );
    argList::addBoolOption
    (
        "primalOnly",
        "Solve primal Navier-Stokes-Brinkman equations only"
    );
    argList::addBoolOption
    (
        "writeCellSummary",
        "Write cell_summary.csv with cell coordinates, fields, and sensitivities"
    );
    argList::addBoolOption
    (
        "writeFields",
        "Write converged volume fields at time 1"
    );

    #include "addCheckCaseOptions.H"
    #include "setRootCaseLists.H"
    #include "createTime.H"
    #include "createMesh.H"
    #include "createControl.H"

    const bool primalOnly = args.found("primalOnly");
    const bool writeCellSummary = args.found("writeCellSummary");
    const bool writeFields = args.found("writeFields");

    #include "createFields.H"
    #include "initContinuityErrs.H"

    const label nMaxPrimalIter =
        simple.dict().getOrDefault<label>("nMaxPrimalIter", 1500);
    const label nMaxAdjointIter =
        simple.dict().getOrDefault<label>("nMaxAdjointIter", 1500);
    const scalar primalTol =
        simple.dict().getOrDefault<scalar>("primalTol", 1e-6);
    const scalar adjointTol =
        simple.dict().getOrDefault<scalar>("adjointTol", 1e-6);

    label primalIters = 0;
    scalar primalRes = 1.0;

    Info<< "\nStarting primal SIMPLE loop (maxIter=" << nMaxPrimalIter
        << ", tol=" << primalTol << ")\n" << endl;

    for (label iter = 1; iter <= nMaxPrimalIter; ++iter)
    {
        primalIters = iter;
        p.storePrevIter();

        tmp<fvVectorMatrix> tUEqn
        (
            fvm::div(phi, U)
          - fvm::laplacian(nu, U)
          + fvm::Sp(alpha, U)
        );
        fvVectorMatrix& UEqn = tUEqn.ref();
        UEqn.relax();

        const scalar resU = cmptMax(solve(UEqn == -fvc::grad(p)).initialResidual());

        volScalarField rAU(1.0/UEqn.A());
        volVectorField HbyA(constrainHbyA(rAU*UEqn.H(), U, p));
        tUEqn.clear();
        surfaceScalarField phiHbyA("phiHbyA", fvc::flux(HbyA));
        adjustPhi(phiHbyA, U, p);
        constrainPressure(p, U, phiHbyA, rAU);

        scalar resP = 0.0;
        while (simple.correctNonOrthogonal())
        {
            fvScalarMatrix pEqn
            (
                fvm::laplacian(rAU, p) == fvc::div(phiHbyA)
            );
            if (p.needReference())
            {
                pEqn.setReference(pRefCell, pRefValue);
            }
            resP = max(resP, pEqn.solve().initialResidual());

            if (simple.finalNonOrthogonalIter())
            {
                phi = phiHbyA - pEqn.flux();
            }
        }

        p.relax();
        U = HbyA - rAU*fvc::grad(p);
        U.correctBoundaryConditions();

        primalRes = max(resU, resP);
        if (iter >= 5 && primalRes < primalTol)
        {
            Info<< "Primal converged at iter " << iter
                << " (maxRes=" << primalRes << ")" << nl << endl;
            break;
        }
    }

    // Compute exact power-loss objective J and area-weighted pressure drop
    scalar J = 0.0;
    scalar pInSum = 0.0;
    scalar areaInSum = 0.0;
    scalar pOutSum = 0.0;
    scalar areaOutSum = 0.0;

    const polyBoundaryMesh& patches = mesh.boundaryMesh();
    forAll(patches, patchI)
    {
        const word& pName = patches[patchI].name();
        const bool isInlet = (pName.rfind("inlet", 0) == 0);
        const bool isOutlet = (pName.rfind("outlet", 0) == 0);
        if (!isInlet && !isOutlet)
        {
            continue;
        }

        const scalarField& pp = p.boundaryField()[patchI];
        const vectorField& Up = U.boundaryField()[patchI];
        const scalarField& phip = phi.boundaryField()[patchI];
        const scalarField& magSfp = mesh.magSf().boundaryField()[patchI];

        J -= gSum((pp + 0.5*magSqr(Up))*phip);

        if (isInlet)
        {
            pInSum += gSum(pp*magSfp);
            areaInSum += gSum(magSfp);
        }
        else if (isOutlet)
        {
            pOutSum += gSum(pp*magSfp);
            areaOutSum += gSum(magSfp);
        }
    }

    const scalar deltaP =
        (pInSum/max(areaInSum, SMALL)) - (pOutSum/max(areaOutSum, SMALL));

    IOstream::defaultPrecision(16);

    Info<< "OBJECTIVE_J = " << J << nl
        << "DELTA_P = " << deltaP << nl << endl;

    label adjointIters = 0;
    scalar adjointRes = 0.0;

    if (!primalOnly)
    {
        Info<< "Starting adjoint SIMPLE loop (maxIter=" << nMaxAdjointIter
            << ", tol=" << adjointTol << ")\n" << endl;

        const volTensorField gradU(fvc::grad(U));

        for (label iter = 1; iter <= nMaxAdjointIter; ++iter)
        {
            adjointIters = iter;
            pa.storePrevIter();

            tmp<fvVectorMatrix> tUaEqn
            (
                fvm::div(-phi, Ua)
              + (gradU & Ua)
              - fvm::laplacian(nu, Ua)
              + fvm::Sp(alpha, Ua)
            );
            fvVectorMatrix& UaEqn = tUaEqn.ref();
            UaEqn.relax();

            const scalar resUa =
                cmptMax(solve(UaEqn == -fvc::grad(pa)).initialResidual());

            volScalarField rAUa(1.0/UaEqn.A());
            volVectorField HbyAa(constrainHbyA(rAUa*UaEqn.H(), Ua, pa));
            tUaEqn.clear();
            surfaceScalarField phiHbyAa("phiHbyAa", fvc::flux(HbyAa));
            adjustPhi(phiHbyAa, Ua, pa);

            scalar resPa = 0.0;
            while (simple.correctNonOrthogonal())
            {
                fvScalarMatrix paEqn
                (
                    fvm::laplacian(rAUa, pa) == fvc::div(phiHbyAa)
                );
                if (pa.needReference())
                {
                    paEqn.setReference(paRefCell, paRefValue);
                }
                resPa = max(resPa, paEqn.solve().initialResidual());

                if (simple.finalNonOrthogonalIter())
                {
                    phia = phiHbyAa - paEqn.flux();
                }
            }

            pa.relax();
            Ua = HbyAa - rAUa*fvc::grad(pa);
            Ua.correctBoundaryConditions();

            adjointRes = max(resUa, resPa);
            if (iter >= 5 && adjointRes < adjointTol)
            {
                Info<< "Adjoint converged at iter " << iter
                    << " (maxRes=" << adjointRes << ")" << nl << endl;
                break;
            }
        }

        sensitivity.primitiveFieldRef() =
            (Ua.primitiveField() & U.primitiveField())*mesh.V().field();
    }

    // Write lightweight metrics.txt for reliable Python parsing
    {
        OFstream mFile(runTime.path()/"metrics.txt");
        mFile.precision(16);
        mFile << "OBJECTIVE_J " << J << nl
              << "DELTA_P " << deltaP << nl
              << "PRIMAL_ITERS " << primalIters << nl
              << "PRIMAL_RES " << primalRes << nl
              << "ADJOINT_ITERS " << adjointIters << nl
              << "ADJOINT_RES " << adjointRes << nl;
    }

    if (writeCellSummary)
    {
        OFstream cFile(runTime.path()/"cell_summary.csv");
        cFile.precision(16);
        cFile << "cell_id,x,y,V,alpha,Ux,Uy,p,Uax,Uay,pa,sensitivity\n";
        const vectorField& C = mesh.C().primitiveField();
        const scalarField& V = mesh.V().field();
        forAll(C, cellI)
        {
            cFile << cellI << ","
                  << C[cellI].x() << ","
                  << C[cellI].y() << ","
                  << V[cellI] << ","
                  << alpha[cellI] << ","
                  << U[cellI].x() << ","
                  << U[cellI].y() << ","
                  << p[cellI] << ","
                  << Ua[cellI].x() << ","
                  << Ua[cellI].y() << ","
                  << pa[cellI] << ","
                  << sensitivity[cellI] << "\n";
        }
    }

    if (writeFields)
    {
        runTime.setTime(1, 1);
        runTime.writeNow();
    }

    Info<< "End\n" << endl;

    return 0;
}
