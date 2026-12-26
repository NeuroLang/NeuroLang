from nl_expr.logic.transformations import (
    AbsorbAssertedConjuncts,
    FactorNegationsOfDisjunctions,
    GuaranteeConjunction,
    MoveNegationsToAtoms,
    MoveQuantifiersUp,
    PushQuantifiersDown,
    RemoveTrivialOperations,
    RemoveUniversalPredicates,
)


AACN = AbsorbAssertedConjuncts()


FNOD = FactorNegationsOfDisjunctions()


GC = GuaranteeConjunction()


MNTA = MoveNegationsToAtoms()


MQU = MoveQuantifiersUp()


PQD = PushQuantifiersDown()


RTO = RemoveTrivialOperations()


RUP = RemoveUniversalPredicates()
